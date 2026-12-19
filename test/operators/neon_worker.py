# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Persistent NeoN evaluation worker for one staged case and executor.

Started as ``python neon_worker.py <executor>`` in the case directory by
``_parity.Worker``; owns the Kokkos runtime of its process, reads the staged fields
once, then serves JSON-line requests from stdin (``{"func", "args", "scheme", "out"}``),
saving each result as ``<out>.npy`` and replying ``#RESULT {...}`` on stdout.

Field values come from the tests via the pybFoam worker: after it persists
``0/<name>``, a ``field.reload`` request re-reads the field from disk into a
fresh NeoN field on this worker's executor (host→device copy on GPU) —
re-registration is safe, the ``VectorCollection`` keys documents uniquely.
``flux.update`` rebuilds ``phi`` from the on-disk ``U`` exactly like startup
(``nfb.create_phi`` runs OpenFOAM's ``fvc::flux``), so both backends consume
the same flux. The live fields are looked up per request from the
``fields`` dict, never captured in the op closures.

Operator notes:
- explicit ops run through ``nfb.evaluate_explicit`` (zero the result vector,
  ``read`` the scheme, ``explicitOperation``); implicit ops through
  ``nfb.evaluate_implicit``, whose matrix-apply ``A·psi - b`` is
  volume-integrated and divided by the cell volumes here.
- div schemes are per-request: the tokens (e.g. ``Gauss upwind``) are handed
  straight to the operator's ``read`` as a TokenList; a request without a
  scheme hands over the mapped ``fvSchemes`` dictionary instead, so the
  operator resolves ``div(phi,<field>)`` itself. Everything else reads
  the staged ``system/fvSchemes`` dictionary.
- grad schemes are per-request too, but always via that dictionary: the
  request's scheme id picks the staged ``grad(U_<scheme>)`` key that
  ``nfb.GradScheme`` resolves (see ``schemes.py``).
- ``simplecFluxCorrection`` overrides ``snGradSchemes/default`` on a *copy* of
  the mapped dictionary, so the requested face-normal gradient reaches
  ``add_consistent_flux_correction`` the same way ``fvc::snGrad`` reads it,
  without disturbing the schemes every other op shares. Applied to a zeroed
  ``phiHbyA``, so the result is the correction term alone.
- the buoyancy helpers (``sn_grad``, ``mag_sf``, ``create_gh``/``create_ghf``, ``FrameGravity``,
  ``constrain_pressure``, ``update_velocity_buoyant``) answer with internal faces
  followed by the boundary faces; ``snGrad`` swaps a copy of the mapped dictionary
  with the requested ``snGradSchemes/default`` into the runtime for the one call,
  since ``sn_grad`` reads the runtime's schemes as ``fvc::snGrad`` does.
- all results are copied to host; every NeoN object stays local to
  ``serve`` so teardown happens before ``nn.finalize()``.
"""

from __future__ import annotations

import gc
import sys
from typing import Any, Callable

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from _serve import Op, serve_ops
from _worker import arg_list
from schemes import div_scheme, grad_key

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.pressure_reference import PressureReference
from neofoam.algorithms.pressure_velocity.neon import p_rgh_equation
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _to_numpy(vec: Any) -> np.ndarray:
    return np.asarray(vec.copy_to_host())


def _surface(field: Any) -> np.ndarray:
    """Cells, or internal and processor faces, followed by the boundary faces."""
    return np.concatenate(
        [_to_numpy(field.internal_vector()), _to_numpy(field.boundary_data_value())]
    )


def serve(executor: str) -> None:
    """Read the case once, then serve requests.

    Everything lives in this frame for the whole serve loop: ``args`` and
    ``run_time`` must stay referenced (pybFoam holds raw references), and all
    NeoN objects must be destroyed when this frame ends — before ``main``
    finalizes Kokkos.
    """
    args = arg_list("neonOpsWorker")
    run_time = pyf.Time(args)
    rt = nfb.create_adapter_run_time(run_time, executor)
    fv_schemes = nfb.map_fv_schemes(rt.fv_schemes_dict)
    build_neon_solver_settings(rt.fv_solution_dict.subDict("solvers"), ("T",))

    def read_diffusivity(name: str) -> Any:
        """``name`` interpolated linearly to the faces, as fvc.laplacian does with it."""
        diffusivity = nn.exp.interpolate(
            nfb.read_scalar_volume_field(rt, name), nn.TokenList(["linear"])
        )
        diffusivity.name = name
        return diffusivity

    fields: dict[str, Any] = {
        "T": nfb.read_scalar_volume_field(rt, "T"),
        "U": nfb.read_vector_volume_field(rt, "U"),
        "rAU": nfb.read_scalar_volume_field(rt, "rAU"),
        "rAtU": nfb.read_scalar_volume_field(rt, "rAtU"),
        "p_rgh": nfb.read_scalar_volume_field(rt, "p_rgh"),
        "Gamma": nfb.create_uniform_surface_field(rt, "Gamma", 1.0),
        "DT": read_diffusivity("DT"),
        "phi": nfb.create_phi(rt, "U"),
    }
    n_cells = fields["T"].n_owned()
    frame_gravity = nfb.FrameGravity(rt)
    volumes = _to_numpy(rt.nf_mesh.cell_volumes)

    def reload_field(name: str, reader: Callable[[], Any]) -> None:
        fields[name] = reader()

    def div_tokens(scheme: str | None, field: str) -> Any:
        expanded = div_scheme(scheme, field)
        if expanded is None:
            return fv_schemes
        if any(_is_number(token) for token in expanded.split()):
            # a limiter coefficient only reaches NeoN as a number when parsed from the
            # dictionary, so such schemes are staged under div<field>_<scheme>
            div_schemes = nn.Dictionary(fv_schemes.subDict("divSchemes"))
            return div_schemes.get_token_list(f"div{field}_{scheme}")
        return nn.TokenList(expanded.split())

    def explicit_scalar(op: Any, schemes: Any) -> np.ndarray:
        result = nn.ScalarVector(rt.executor, n_cells, 0.0)
        nfb.evaluate_explicit(op, schemes, result)
        return _to_numpy(result)

    def explicit_vector(op: Any, schemes: Any) -> np.ndarray:
        result = nn.VectorVector(rt.executor, n_cells, nn.Vec3(0.0, 0.0, 0.0))
        nfb.evaluate_explicit(op, schemes, result)
        return _to_numpy(result)

    def implicit_scalar(op: Any, psi: Any, schemes: Any) -> np.ndarray:
        result = nn.ScalarVector(rt.executor, n_cells, 0.0)
        nfb.evaluate_implicit(op, schemes, psi, result)
        return _to_numpy(result) / volumes

    def implicit_vector(op: Any, psi: Any, schemes: Any) -> np.ndarray:
        result = nn.VectorVector(rt.executor, n_cells, nn.Vec3(0.0, 0.0, 0.0))
        nfb.evaluate_implicit(op, schemes, psi, result)
        return _to_numpy(result) / volumes[:, None]

    def grad_tensor(scheme: str, field: str) -> np.ndarray:
        """grad(<field>) under the staged ``grad(<field>_<scheme>)``, 9 per cell."""
        grad = nfb.GradScheme(rt, grad_key(scheme, field)).grad_tensor(fields[field])
        return _to_numpy(grad.internal_vector())

    def simplec_flux_correction(scheme: str) -> np.ndarray:
        """The SIMPLEC correction alone — added onto a zeroed phiHbyA."""
        schemes = nn.Dictionary(fv_schemes)
        sn_grad_schemes = nn.Dictionary()
        sn_grad_schemes.insert_string("default", scheme)
        schemes.insert_dict("snGradSchemes", sn_grad_schemes)
        phi_hbya = nfb.create_uniform_surface_field(rt, "phiHbyA", 0.0)
        nfb.add_consistent_flux_correction(
            phi_hbya, fields["rAU"], fields["rAtU"], fields["T"], schemes
        )
        return _to_numpy(phi_hbya.internal_vector())

    def with_sn_grad_scheme(scheme: str) -> Any:
        """A copy of the mapped dictionary whose snGradSchemes/default is ``scheme``."""
        schemes = nn.Dictionary(fv_schemes)
        sn_grad_schemes = nn.Dictionary()
        sn_grad_schemes.insert_string("default", scheme)
        schemes.insert_dict("snGradSchemes", sn_grad_schemes)
        return schemes

    def sn_grad(scheme: str) -> np.ndarray:
        """``nfb.sn_grad(T)`` with ``scheme`` as the runtime's snGradSchemes default."""
        staged = rt.fv_schemes_dict
        rt.fv_schemes_dict = with_sn_grad_scheme(scheme)
        try:
            return _surface(nfb.sn_grad(rt, fields["T"]))
        finally:
            rt.fv_schemes_dict = staged

    def linear() -> Any:
        """A linear face interpolation."""
        return nn.SurfaceInterpolationScalar(rt.executor, rt.nf_mesh, nn.TokenList(["linear"]))

    def buoyancy_flux() -> Any:
        """``flux(U) + flux(U)*interpolate(T)``: the OpenFOAM worker's phiHbyA."""
        return nfb.flux(fields["U"]) + nfb.flux(fields["U"]) * linear().interpolate(fields["T"])

    def constrain_pressure() -> np.ndarray:
        """The boundary snGrad of p_rgh once constrain_pressure set its walls' gradient."""
        rauf = linear().interpolate(fields["rAU"])
        nfb.constrain_pressure(fields["p_rgh"], fields["U"], buoyancy_flux(), rauf)
        return _to_numpy(nfb.sn_grad(rt, fields["p_rgh"]).boundary_data_value())

    def constrain_pressure_foreign_mesh() -> None:
        """constrain_pressure with a phiHbyA on another mesh: must raise."""
        mesh = nn.create_single_cell_mesh(nn.SerialExecutor())
        foreign = nn.ScalarSurfaceField(nn.SerialExecutor(), "phiHbyA", mesh)
        rauf = linear().interpolate(fields["rAU"])
        nfb.constrain_pressure(fields["p_rgh"], fields["U"], foreign, rauf)

    def update_velocity_buoyant() -> np.ndarray:
        """``U + rAU*reconstruct(flux(U)*snGrad(T)/rAUf)`` into a fresh copy of U."""
        rauf = linear().interpolate(fields["rAU"])
        numerator = nfb.flux(fields["U"]) * nfb.sn_grad(rt, fields["T"])
        corrected = nfb.read_vector_volume_field(rt, "U")
        nfb.update_velocity_buoyant(fields["U"], fields["rAU"], numerator, rauf, corrected)
        return _to_numpy(corrected.internal_vector())

    def viscous_stress(gradient: str) -> np.ndarray:
        """div(nu*dev2(T(grad(U)))) with nu = 1, nut = 0, the momentum equation's explicit term."""
        nu = nfb.create_uniform_volume_field(rt, "nu", 1.0)
        nut = nfb.create_uniform_volume_field(rt, "nut", 0.0)
        operator = (
            nfb.GaussGreenGrad(rt) if gradient == "GaussGreenGrad" else nfb.GradScheme(rt, "U")
        )
        grad_u = operator.grad_tensor(fields["U"])
        return explicit_vector(nfb.viscous_stress(nu, nut, grad_u), fv_schemes)

    def grad_tensor_from_schemes(scheme: str, field: str) -> np.ndarray:
        """``nfb.exp.grad`` with the staged ``grad(<field>_<scheme>)`` entry as grad(<field>)."""
        schemes = nn.Dictionary(fv_schemes)
        grad_schemes = nn.Dictionary(schemes.subDict("gradSchemes"))
        staged = grad_schemes.get_token_list(f"grad({grad_key(scheme, field)})")
        grad_schemes.insert_token_list(f"grad({field})", staged)
        schemes.insert_dict("gradSchemes", grad_schemes)
        return _to_numpy(nfb.exp.grad(fields[field], schemes).internal_vector())

    def laplacian_flux() -> np.ndarray:
        """``nfb.flux`` of the assembled laplacian(Gamma, T) equation."""
        laplacian = nn.ExpressionScalar(rt.executor) + nn.imp.laplacian(
            fields["Gamma"], fields["T"]
        )
        eqn = nfb.PDESolverScalar(laplacian, fields["T"], rt)
        eqn.assemble()
        return _to_numpy(nfb.flux(eqn).internal_vector())

    def div_flux() -> np.ndarray:
        """``nfb.flux`` of the assembled div(phi, T) equation: an asymmetric matrix."""
        div = nn.ExpressionScalar(rt.executor) + nn.imp.div(fields["phi"], fields["T"])
        eqn = nfb.PDESolverScalar(div, fields["T"], rt)
        eqn.assemble()
        return _to_numpy(nfb.flux(eqn).internal_vector())

    def ddt_corr(schemes_source: str) -> np.ndarray:
        """``nfb.exp.ddt_corr(U, phi)`` with the case's fvSchemes or with no ddtSchemes at all."""
        schemes = fv_schemes if schemes_source == "fvSchemes" else nn.Dictionary()
        # the BDF1 correction reads U and phi at the old time, as a solver step would
        nn.rotate_old_times(fields["U"])
        nn.rotate_old_times(fields["phi"])
        corr = nfb.exp.ddt_corr(fields["U"], fields["phi"], rt.dt, schemes)
        return _to_numpy(corr.internal_vector())

    def input_refcounts(call: str) -> np.ndarray:
        """``sys.getrefcount`` of the input before, while and after the result of ``call`` lives.

        A ``keep_alive<0, 1>`` result holds one reference to its input."""
        if call == "flux(eqn)":
            laplacian = nn.ExpressionScalar(rt.executor) + nn.imp.laplacian(
                fields["Gamma"], fields["T"]
            )
            source = nfb.PDESolverScalar(laplacian, fields["T"], rt)
            source.assemble()
        elif call == "exp.ddt_corr(U)":
            source = fields["U"]
            nn.rotate_old_times(source)
            nn.rotate_old_times(fields["phi"])
        else:
            source = fields["U" if call == "exp.grad(U)" else "T"]
        calls: dict[str, Callable[[], Any]] = {
            "exp.grad(U)": lambda: nfb.exp.grad(source, fv_schemes),
            "exp.grad(T)": lambda: nfb.exp.grad(source, fv_schemes),
            "exp.ddt_corr(U)": lambda: nfb.exp.ddt_corr(source, fields["phi"], rt.dt, fv_schemes),
            "flux(eqn)": lambda: nfb.flux(source),
        }
        before = sys.getrefcount(source)
        result = calls[call]()
        alive = sys.getrefcount(source)
        del result
        after = sys.getrefcount(source)
        return np.array([before, alive, after])

    def convection_rau(relax: str) -> np.ndarray:
        """rAU of the assembled div(phi, U) equation, with or without ``relax()``."""
        div = nn.ExpressionVector(rt.executor) + nn.imp.div(fields["phi"], fields["U"])
        eqn = nfb.PDESolverVec3(div, fields["U"], rt)
        if relax == "relaxed":
            eqn.relax()
        eqn.assemble_and_relax()
        rau, _ = nfb.compute_rau_and_hbya(eqn)
        return _to_numpy(rau.internal_vector())

    def relaxed_convection_diagonal(alpha: float) -> np.ndarray:
        """1/rAU of the div(phi, U) equation after ``nfb.relax(system, U, alpha)``."""
        div = nn.ExpressionVector(rt.executor) + nn.imp.div(fields["phi"], fields["U"])
        eqn = nfb.PDESolverVec3(div, fields["U"], rt)
        eqn.assemble()
        nfb.relax(eqn.linear_system(), fields["U"], alpha)
        rau, _ = nfb.compute_rau_and_hbya(eqn)
        return 1.0 / _to_numpy(rau.internal_vector())

    def evaluate_sum(name: str, kind: str) -> np.ndarray:
        """``nfb.evaluate(div(phi, f) + laplacian(Gamma, f))``; ``kind`` other than ``explicit``
        puts an implicit laplacian into the sum, which must raise."""
        psi, gamma = fields[name], fields["Gamma"]
        laplacian = (nn.exp if kind == "explicit" else nn.imp).laplacian(gamma, psi)
        if name == "T":
            expr = nn.ExpressionScalar(rt.executor) + nn.exp.div(fields["phi"], psi)
        else:
            expr = nn.ExpressionVector(rt.executor) + nfb.exp_div(fields["phi"], psi)
        return _to_numpy(nfb.evaluate(expr + laplacian, rt.nf_mesh, fv_schemes))

    def system_residual(name: str, x: str) -> np.ndarray:
        """``nfb.residual`` of the assembled div(phi, f) + laplacian(Gamma, f), per volume;
        ``x`` other than ``field`` passes a vector of the wrong size, which must raise."""
        psi = fields[name]
        operators = nn.imp.div(fields["phi"], psi), nn.imp.laplacian(fields["Gamma"], psi)
        if name == "T":
            expr = nn.ExpressionScalar(rt.executor) + operators[0] + operators[1]
            eqn, wrong = nfb.PDESolverScalar(expr, psi, rt), nn.ScalarVector(rt.executor, 1)
        else:
            expr = nn.ExpressionVector(rt.executor) + operators[0] + operators[1]
            eqn, wrong = nfb.PDESolverVec3(expr, psi, rt), nn.VectorVector(rt.executor, 1)
        eqn.assemble()
        values = psi if x == "field" else wrong
        result = _to_numpy(nfb.residual(eqn.linear_system(), values))
        return (result.T / volumes).T

    def frame_gravity_at(t: str) -> Any:
        frame_gravity.update(float(t))
        return frame_gravity

    def solve_closed_box(reference_cell: str) -> np.ndarray:
        """T solved by ``p_rgh_equation`` without a flux, pinned in ``reference_cell``."""
        psi = nfb.read_scalar_volume_field(rt, "T")
        no_flux = nfb.create_uniform_surface_field(rt, "phiHbyA", 0.0)
        # setRefCell gives -1 on the ranks that do not own the cell
        cell = int(reference_cell) if pyf.Pstream.master() else -1
        reference = PressureReference(cell=cell, value=0.0, needs_ref=True)
        p_rgh_equation(psi, fields["Gamma"], no_flux, rt, reference).solve()
        return _to_numpy(psi.internal_vector())

    def write_flux() -> None:
        """phi written as ``phiWritten`` for the pybFoam worker to read."""
        phi = fields["phi"] * 1.0
        phi.name = "phiWritten"
        nfb.write_flux(phi, rt)

    def bounded(lower: str) -> np.ndarray:
        """The cells of T after ``nfb.bound``, then its linear face values."""
        field = nfb.read_scalar_volume_field(rt, "T")
        nfb.bound(field, float(lower))
        return np.concatenate(
            [_to_numpy(field.internal_vector()), _surface(linear().interpolate(field))]
        )

    def after(statement: str) -> Any:
        """The field ``x`` that *statement* makes of ``T``, ``U`` and ``stale``.

        ``T`` and ``U`` are read from the case; ``stale`` is uniform 2, its ghost cells never
        exchanged. ``one`` is a uniform surface field."""
        stale = nn.ScalarVolumeField(rt.executor, "stale", rt.nf_mesh)
        stale[:] = 2.0
        names = {"T": nfb.read_scalar_volume_field(rt, "T"), "stale": stale}
        names["U"] = nfb.read_vector_volume_field(rt, "U")
        names |= {"nfb": nfb, "nn": nn, "rt": rt, "phi": fields["phi"], "np": np}
        names["one"] = nfb.create_uniform_surface_field(rt, "one", 1.0)
        names["gauss_linear"] = nn.TokenList(["Gauss", "linear"])
        exec(statement, names)  # noqa: S102 — the statements are the rows of a test table
        return names["x"]

    def interpolation_raises(statement: str) -> np.ndarray:
        """Whether interpolating ``x`` after *statement* raises."""
        field = after(statement)
        try:
            linear().interpolate(field)
        except RuntimeError:
            return np.array(True)
        return np.array(False)

    def interpolate_t(_s: Any, _d: Any) -> np.ndarray:
        interp = nn.SurfaceInterpolationScalar(rt.executor, rt.nf_mesh, nn.TokenList(["linear"]))
        return _to_numpy(interp.interpolate(fields["T"]).internal_vector())

    ops: dict[tuple[str, tuple[str, ...]], Op] = {
        ("field.reload", ("T",)): lambda s, d: reload_field(
            "T", lambda: nfb.read_scalar_volume_field(rt, "T")
        ),
        ("field.reload", ("U",)): lambda s, d: reload_field(
            "U", lambda: nfb.read_vector_volume_field(rt, "U")
        ),
        ("field.reload", ("DT",)): lambda s, d: reload_field("DT", lambda: read_diffusivity("DT")),
        ("field.reload", ("rAU",)): lambda s, d: reload_field(
            "rAU", lambda: nfb.read_scalar_volume_field(rt, "rAU")
        ),
        ("field.reload", ("rAtU",)): lambda s, d: reload_field(
            "rAtU", lambda: nfb.read_scalar_volume_field(rt, "rAtU")
        ),
        ("field.reload", ("p_rgh",)): lambda s, d: reload_field(
            "p_rgh", lambda: nfb.read_scalar_volume_field(rt, "p_rgh")
        ),
        ("snGrad", ("T",)): lambda s, d: sn_grad(s),
        ("snGrad.schemes", ("T",)): lambda s, d: _surface(
            nfb.exp.sn_grad(fields["T"], with_sn_grad_scheme(s))
        ),
        ("magSf", ()): lambda s, d: _surface(nfb.mag_sf(rt)),
        ("gh", ()): lambda s, d: np.concatenate(
            [
                _to_numpy(nfb.create_gh(rt).internal_vector()),
                _to_numpy(nfb.create_gh(rt).boundary_data_value()),
            ]
        ),
        ("ghf", ()): lambda s, d: _surface(nfb.create_ghf(rt)),
        ("frameGravity.gh", ()): lambda s, d: _surface(frame_gravity_at(s).gh),
        ("frameGravity.ghf", ()): lambda s, d: _surface(frame_gravity_at(s).ghf),
        ("constrainPressure", ("p_rgh", "U", "rAU", "T")): lambda s, d: constrain_pressure(),
        ("constrainPressure.foreignMesh", ("p_rgh", "U", "rAU")): lambda s, d: (
            constrain_pressure_foreign_mesh()
        ),
        ("updateVelocityBuoyant", ("U", "rAU", "T")): lambda s, d: update_velocity_buoyant(),
        ("flux.update", ("U",)): lambda s, d: reload_field("phi", lambda: nfb.create_phi(rt, "U")),
        ("phi", ()): lambda s, d: _surface(fields["phi"]),
        ("flux.write", ()): lambda s, d: write_flux(),
        ("bound", ("T",)): lambda s, d: bounded(s),
        ("ghosts_exchanged", ()): lambda s, d: np.array(after(s).ghosts_exchanged()),
        ("interpolate.raises", ()): lambda s, d: interpolation_raises(s),
        ("interpolate.after", ()): lambda s, d: _surface(linear().interpolate(after(s))),
        ("interpolate", ("T",)): interpolate_t,
        ("interpolate.schemes", ("T",)): lambda s, d: _to_numpy(
            nn.exp.interpolate(fields["T"], fv_schemes).internal_vector()
        ),
        ("flux", ("U",)): lambda s, d: _to_numpy(nfb.flux(fields["U"]).internal_vector()),
        ("imp.laplacian.flux", ("Gamma", "T")): lambda s, d: laplacian_flux(),
        ("imp.div.flux", ("phi", "T")): lambda s, d: div_flux(),
        ("exp.ddtCorr", ("U", "phi")): lambda s, d: ddt_corr(s),
        ("imp.div.rAU", ("phi", "U")): lambda s, d: convection_rau(s),
        ("imp.div.relax.A", ("phi", "U")): lambda s, d: relaxed_convection_diagonal(float(s)),
        ("refcounts", ()): lambda s, d: input_refcounts(s),
        ("exp.grad.schemes", ("T",)): lambda s, d: _to_numpy(
            nfb.exp.grad(fields["T"], fv_schemes).internal_vector()
        ),
        ("simplecFluxCorrection", ("rAU", "rAtU", "T")): lambda s, d: simplec_flux_correction(s),
        ("exp.grad", ("T",)): lambda s, d: explicit_vector(nn.exp.grad(fields["T"]), fv_schemes),
        ("evaluate", ("T",)): lambda s, d: evaluate_sum("T", s),
        ("evaluate", ("U",)): lambda s, d: evaluate_sum("U", s),
        ("p_rghEquation", ("T",)): lambda s, d: solve_closed_box(s),
        ("residual", ("T",)): lambda s, d: system_residual("T", s),
        ("residual", ("U",)): lambda s, d: system_residual("U", s),
        ("exp.gradTensor", ("U",)): lambda s, d: grad_tensor(s, "U"),
        ("exp.gradTensor.schemes", ("U",)): lambda s, d: grad_tensor_from_schemes(s, "U"),
        ("exp.viscousStress", ("U",)): lambda s, d: viscous_stress(s),
        ("exp.div", ("phi",)): lambda s, d: explicit_scalar(nn.exp.div(fields["phi"]), fv_schemes),
        ("exp.div", ("phi", "T")): lambda s, d: explicit_scalar(
            nn.exp.div(fields["phi"], fields["T"]), div_tokens(s, "T")
        ),
        ("exp.div", ("phi", "U")): lambda s, d: explicit_vector(
            nfb.exp_div(fields["phi"], fields["U"]), div_tokens(s, "U")
        ),
        ("exp.laplacian", ("Gamma", "T")): lambda s, d: explicit_scalar(
            nn.exp.laplacian(fields["Gamma"], fields["T"]), fv_schemes
        ),
        ("exp.laplacian", ("Gamma", "U")): lambda s, d: explicit_vector(
            nn.exp.laplacian(fields["Gamma"], fields["U"]), fv_schemes
        ),
        ("exp.laplacian", ("DT", "T")): lambda s, d: explicit_scalar(
            nn.exp.laplacian(fields["DT"], fields["T"]), nn.TokenList(s.split())
        ),
        ("imp.div", ("phi", "T")): lambda s, d: implicit_scalar(
            nn.imp.div(fields["phi"], fields["T"]), fields["T"], div_tokens(s, "T")
        ),
        ("imp.div", ("phi", "U")): lambda s, d: implicit_vector(
            nn.imp.div(fields["phi"], fields["U"]), fields["U"], div_tokens(s, "U")
        ),
        ("imp.laplacian", ("Gamma", "T")): lambda s, d: implicit_scalar(
            nn.imp.laplacian(fields["Gamma"], fields["T"]), fields["T"], fv_schemes
        ),
        ("imp.laplacian", ("Gamma", "U")): lambda s, d: implicit_vector(
            nn.imp.laplacian(fields["Gamma"], fields["U"]), fields["U"], fv_schemes
        ),
    }
    serve_ops(ops)


def main() -> None:
    nn.initialize(["neonOpsWorker"])
    serve(sys.argv[1])
    gc.collect()  # drop any cyclic refs holding Kokkos views before finalize
    nn.finalize()


if __name__ == "__main__":
    main()
