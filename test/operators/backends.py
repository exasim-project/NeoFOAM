# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``pyb`` / ``nb`` backend singletons the tests call operators on.

Every backend method forwards the call to a persistent worker subprocess
bound to the staged case of the field's ``case``/``executor`` (tests obtain
fields from ``case_setup.simulation(...)``), executes the real operator
there, and returns the internal field as a numpy array (neon results are
copied to host).

The mapping is one-to-one: ``pyb.fvc.div(phi, U, scheme=...)`` runs
``fvc.div(phi, U, scheme=...)`` in the pybFoam worker; ``nb.imp.div(...)``
assembles the implicit NeoN operator and applies its matrix. See
``of_worker.py`` / ``neon_worker.py`` for the exact per-operator code.

The protocol and the worker management are in ``test/_parity.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from _parity import Worker
    from case_setup import Field

# The session's WorkerPool (staging + worker management); set by the autouse
# fixture in conftest.py.
POOL: Any = None


def _of_worker(field: "Field") -> "Worker":
    return POOL.of_worker(field.case)


def _neon_worker(field: "Field") -> "Worker":
    return POOL.neon_worker(field.case, field.executor)


def _names(fields: "tuple[Field, ...]") -> tuple[str, ...]:
    return tuple(field.name for field in fields)


class PybFvc:
    """``pybFoam.fvc`` — explicit operators, evaluated in the pybFoam worker."""

    def interpolate(self, field: "Field") -> np.ndarray:
        return _of_worker(field).evaluate("fvc.interpolate", (field.name,))

    def flux(self, field: "Field") -> np.ndarray:
        return _of_worker(field).evaluate("fvc.flux", (field.name,))

    def grad(self, field: "Field") -> np.ndarray:
        return _of_worker(field).evaluate("fvc.grad", (field.name,))

    def grad_tensor(self, field: "Field", scheme: str) -> np.ndarray:
        """grad(field) under ``scheme``, as (n, 9) per-cell tensor components."""
        return _of_worker(field).evaluate("fvc.gradTensor", (field.name,), scheme)

    def div(self, *fields: "Field", scheme: str = "linear") -> np.ndarray:
        return _of_worker(fields[0]).evaluate("fvc.div", _names(fields), scheme)

    def laplacian(self, gamma: "Field", field: "Field", scheme: str | None = None) -> np.ndarray:
        return _of_worker(field).evaluate("fvc.laplacian", (gamma.name, field.name), scheme)

    def simplec_flux_correction(
        self, rau: "Field", ratu: "Field", p: "Field", scheme: str
    ) -> np.ndarray:
        """``interpolate(rAtU - rAU) * snGrad(p) * magSf`` under ``scheme``.

        The SIMPLEC flux correction as the ``incompressibleFluid`` solver
        writes it; ``scheme`` is handed to ``fvc.snGrad`` inline."""
        return _of_worker(rau).evaluate("fvc.simplecFluxCorrection", _names((rau, ratu, p)), scheme)

    def sn_grad(self, field: "Field", scheme: str) -> np.ndarray:
        """``fvc.snGrad(field, scheme)``: internal faces, then the boundary faces."""
        return _of_worker(field).evaluate("fvc.snGrad", (field.name,), scheme)


class PybBuoyancy:
    """The OpenFOAM side of the Boussinesq helpers: mesh geometry and pEqn.H steps."""

    def face_centres(self, case: str) -> np.ndarray:
        """``mesh.Cf()``: internal faces, then the boundary faces."""
        return POOL.of_worker(case).evaluate("mesh.Cf", ())

    def mag_sf(self, case: str) -> np.ndarray:
        """``mesh.magSf()``: internal faces, then the boundary faces."""
        return POOL.of_worker(case).evaluate("mesh.magSf", ())

    def constrain_pressure(
        self, p_rgh: "Field", u: "Field", rau: "Field", t: "Field"
    ) -> np.ndarray:
        """The walls' gradient ``constrainPressure`` gives ``p_rgh``."""
        # phiHbyA = flux(U) + flux(U)*interpolate(T), rAUf = interpolate(rAU)
        return _of_worker(p_rgh).evaluate("constrainPressure", _names((p_rgh, u, rau, t)))

    def update_velocity_buoyant(self, u: "Field", rau: "Field", t: "Field") -> np.ndarray:
        """``U + rAU*reconstruct(flux(U)*snGrad(T)/rAUf)``."""
        return _of_worker(u).evaluate("updateVelocityBuoyant", _names((u, rau, t)))


class PybFvm:
    """``pybFoam.fvm`` — implicit operators, returned as the matrix applied to
    the current field (``M & psi``)."""

    def div(self, *fields: "Field", scheme: str | None = "linear") -> np.ndarray:
        return _of_worker(fields[0]).evaluate("fvm.div", _names(fields), scheme)

    def laplacian(self, gamma: "Field", field: "Field") -> np.ndarray:
        return _of_worker(field).evaluate("fvm.laplacian", (gamma.name, field.name))

    def div_flux(self, phi: "Field", field: "Field") -> np.ndarray:
        """``fvMatrix::flux()`` of the ``fvm.div`` matrix under the case's ``div(phi,<field>)``."""
        return _of_worker(field).evaluate("fvm.div.flux", (phi.name, field.name))

    def div_relaxed_diagonal(self, phi: "Field", U: "Field", alpha: float) -> np.ndarray:
        """``A()`` of the ``fvm.div(phi, U)`` matrix after ``relax(alpha)``."""
        return _of_worker(U).evaluate("fvm.div.relax.A", (phi.name, U.name), str(alpha))

    def laplacian_flux(self, gamma: "Field", field: "Field") -> np.ndarray:
        """``fvMatrix::flux()`` of the ``fvm.laplacian`` matrix: the face flux it implies."""
        return _of_worker(field).evaluate("fvm.laplacian.flux", (gamma.name, field.name))


class PybBackend:
    """The pybFoam (OpenFOAM) backend."""

    def __init__(self) -> None:
        self.fvc = PybFvc()
        self.fvm = PybFvm()
        self.buoyancy = PybBuoyancy()


class NeonExp:
    """``neon.exp`` — explicit DSL operators (``nfb.evaluate_explicit``)."""

    def grad(self, field: "Field") -> np.ndarray:
        return _neon_worker(field).evaluate("exp.grad", (field.name,))

    def grad_from_schemes(self, field: "Field") -> np.ndarray:
        """``nfb.exp.grad(field, schemes)``: the case's gradSchemes grad(<field>)."""
        return _neon_worker(field).evaluate("exp.grad.schemes", (field.name,))

    def ddt_corr(self, U: "Field", phi: "Field", schemes_source: str) -> np.ndarray:
        """``nfb.exp.ddt_corr(U, phi, dt, schemes)``; ``schemes_source`` is ``fvSchemes`` (the
        case's) or ``noDdtSchemes`` (an fvSchemes without a ddtSchemes section)."""
        return _neon_worker(U).evaluate("exp.ddtCorr", (U.name, phi.name), schemes_source)

    def grad_tensor(self, field: "Field", scheme: str) -> np.ndarray:
        """``nfb.GradScheme(...).grad_tensor(field)`` under the staged
        ``grad(<field>_<scheme>)`` entry, as (n, 9) components."""
        return _neon_worker(field).evaluate("exp.gradTensor", (field.name,), scheme)

    def grad_tensor_from_schemes(self, field: "Field", scheme: str) -> np.ndarray:
        """``nfb.exp.grad(field, schemes)`` with ``scheme`` as the grad(<field>) entry."""
        return _neon_worker(field).evaluate("exp.gradTensor.schemes", (field.name,), scheme)

    def div(self, *fields: "Field", scheme: str = "linear") -> np.ndarray:
        return _neon_worker(fields[0]).evaluate("exp.div", _names(fields), scheme)

    def laplacian(self, gamma: "Field", field: "Field", scheme: str | None = None) -> np.ndarray:
        return _neon_worker(field).evaluate("exp.laplacian", (gamma.name, field.name), scheme)

    def viscous_stress(self, field: "Field") -> np.ndarray:
        """``nfb.viscous_stress``: div(nu*dev2(T(grad(field)))) with nu = 1, nut = 0."""
        return _neon_worker(field).evaluate("exp.viscousStress", (field.name,))


class NeonImp:
    """``neon.imp`` — implicit DSL operators, assembled via
    ``nfb.evaluate_implicit`` and returned as ``(A·psi - b) / V``.

    ``scheme=None`` skips the per-request tokens so the operator resolves its
    scheme from the mapped ``fvSchemes`` dictionary instead."""

    def div(self, *fields: "Field", scheme: str | None = "linear") -> np.ndarray:
        return _neon_worker(fields[0]).evaluate("imp.div", _names(fields), scheme)

    def laplacian(self, gamma: "Field", field: "Field") -> np.ndarray:
        return _neon_worker(field).evaluate("imp.laplacian", (gamma.name, field.name))

    def div_flux(self, phi: "Field", field: "Field") -> np.ndarray:
        """``nfb.flux(eqn)`` of the assembled ``nn.imp.div`` equation."""
        return _neon_worker(field).evaluate("imp.div.flux", (phi.name, field.name))

    def div_rau(self, phi: "Field", U: "Field", relax: str) -> np.ndarray:
        """``rAU`` of the assembled ``nn.imp.div(phi, U)`` equation; ``relax`` is ``relaxed``
        (``eqn.relax()`` called) or ``unrelaxed``."""
        return _neon_worker(U).evaluate("imp.div.rAU", (phi.name, U.name), relax)

    def div_relaxed_diagonal(self, phi: "Field", U: "Field", alpha: float) -> np.ndarray:
        """``1/rAU`` of the assembled ``nn.imp.div(phi, U)`` equation after
        ``nfb.relax(eqn.linear_system(), U, alpha)``."""
        return _neon_worker(U).evaluate("imp.div.relax.A", (phi.name, U.name), str(alpha))

    def laplacian_flux(self, gamma: "Field", field: "Field") -> np.ndarray:
        """``nfb.flux(eqn)`` of the assembled ``nn.imp.laplacian`` equation."""
        return _neon_worker(field).evaluate("imp.laplacian.flux", (gamma.name, field.name))


class NeonBackend:
    """The neon (NeoN) backend.

    Surface results (``interpolate``, ``flux``, ``simplec_flux_correction``)
    keep NeoN's layout — internal faces first, boundary faces appended — the
    tests slice to the OpenFOAM length.
    """

    def __init__(self) -> None:
        self.exp = NeonExp()
        self.imp = NeonImp()
        self.buoyancy = NeonBuoyancy()

    def evaluate_sum(self, field: "Field", laplacian: str = "explicit") -> np.ndarray:
        """``nfb.evaluate`` of div(phi, field) + laplacian(Gamma, field)."""
        return _neon_worker(field).evaluate("evaluate", (field.name,), laplacian)

    def residual(self, field: "Field", x: str = "field") -> np.ndarray:
        """``nfb.residual`` of the assembled div(phi, field) + laplacian(Gamma, field) / V."""
        return _neon_worker(field).evaluate("residual", (field.name,), x)

    def interpolate(self, field: "Field") -> np.ndarray:
        return _neon_worker(field).evaluate("interpolate", (field.name,))

    def interpolate_from_schemes(self, field: "Field") -> np.ndarray:
        """``nn.exp.interpolate(field, schemes)``: the case's interpolationSchemes."""
        return _neon_worker(field).evaluate("interpolate.schemes", (field.name,))

    def flux(self, field: "Field") -> np.ndarray:
        return _neon_worker(field).evaluate("flux", (field.name,))

    def simplec_flux_correction(
        self, rau: "Field", ratu: "Field", p: "Field", scheme: str
    ) -> np.ndarray:
        """``nfb.add_consistent_flux_correction`` on a zeroed ``phiHbyA``.

        The result is the correction term alone; ``scheme`` reaches the
        operator as the ``snGradSchemes/default`` entry of the fvSchemes
        dictionary the worker hands over, as ``fvc::snGrad`` reads it."""
        return _neon_worker(rau).evaluate("simplecFluxCorrection", _names((rau, ratu, p)), scheme)

    def input_refcounts(self, field: "Field", call: str) -> np.ndarray:
        """``sys.getrefcount`` of the input of ``call`` before, while and after its result
        lives; ``field`` picks the worker, ``call`` is ``exp.grad(U)``, ``exp.grad(T)``,
        ``exp.ddt_corr(U)`` or ``flux(eqn)`` (the assembled laplacian(Gamma,T) equation)."""
        return _neon_worker(field).evaluate("refcounts", (), call)


class NeonBuoyancy:
    """The NeoFOAM Boussinesq helpers (``nfb.sn_grad``, ``mag_sf``, ``create_gh`` …)."""

    # surface results: internal faces, then the boundary faces

    def sn_grad(self, field: "Field", scheme: str) -> np.ndarray:
        """``nfb.sn_grad(field)`` with ``scheme`` as the snGrad default."""
        return _neon_worker(field).evaluate("snGrad", (field.name,), scheme)

    def sn_grad_from_schemes(self, field: "Field", scheme: str) -> np.ndarray:
        """``nfb.exp.sn_grad(field, schemes)`` with ``scheme`` as the snGrad default."""
        return _neon_worker(field).evaluate("snGrad.schemes", (field.name,), scheme)

    def mag_sf(self, case: str, executor: str) -> np.ndarray:
        """``nfb.mag_sf``."""
        return POOL.neon_worker(case, executor).evaluate("magSf", ())

    def gh(self, case: str, executor: str) -> np.ndarray:
        """``create_gh``: the cells, then the boundary faces."""
        return POOL.neon_worker(case, executor).evaluate("gh", ())

    def ghf(self, case: str, executor: str) -> np.ndarray:
        """``create_ghf``."""
        return POOL.neon_worker(case, executor).evaluate("ghf", ())

    def frame_head(self, head: str, case: str, executor: str, t: float) -> np.ndarray:
        """``FrameGravity``'s ``gh`` or ``ghf`` moved to ``t``, then the boundary faces."""
        return POOL.neon_worker(case, executor).evaluate(f"frameGravity.{head}", (), repr(t))

    def p_rgh_equation(self, field: "Field", reference_cell: int) -> np.ndarray:
        """``field`` solved by ``p_rgh_equation`` without a flux, pinned in ``reference_cell``."""
        return _neon_worker(field).evaluate("p_rghEquation", (field.name,), str(reference_cell))

    def constrain_pressure(
        self, p_rgh: "Field", u: "Field", rau: "Field", t: "Field"
    ) -> np.ndarray:
        """The boundary snGrad of ``p_rgh`` after ``constrain_pressure``."""
        return _neon_worker(p_rgh).evaluate("constrainPressure", _names((p_rgh, u, rau, t)))

    def constrain_pressure_with_foreign_flux(
        self, p_rgh: "Field", u: "Field", rau: "Field"
    ) -> None:
        """``constrain_pressure`` with a phiHbyA on a one-cell mesh of its own."""
        _neon_worker(p_rgh).command("constrainPressure.foreignMesh", _names((p_rgh, u, rau)))

    def update_velocity_buoyant(self, u: "Field", rau: "Field", t: "Field") -> np.ndarray:
        """``U + rAU*reconstruct(flux(U)*snGrad(T)/rAUf)``."""
        return _neon_worker(u).evaluate("updateVelocityBuoyant", _names((u, rau, t)))


pyb = PybBackend()
nb = NeonBackend()
