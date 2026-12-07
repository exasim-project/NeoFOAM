# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""potentialFoam tool: the initial potential flow of the velocity, as OpenFOAM's potentialFoam.

As ``potentialFoam [-pName <p>] [-writephi]`` (v2406): it reads ``U`` from the start
time, zeroes its cells, takes the face flux of its boundary values and solves
``laplacian(1, Phi) == div(phi)`` for the velocity potential ``Phi``, in the
non-orthogonal corrector loop of the ``potentialFlow`` block of fvSolution. ``Phi`` is
fixed where the pressure ``pName`` is, which is read when it is there and else fixed
where ``U`` is not. The corrected flux gives ``U`` back by ``reconstruct``; ``U`` is
written, ``phi`` with ``writephi``. The pressure and ``Phi`` are not written, as the
utility's defaults. After splitMeshRegions it runs on every region the split wrote, or
on the ``regions`` listed, as ``-region``; else on the case's mesh. The tool works on
the files of the start time: it hands no mesh on (``produces_mesh=False``).
``backend: pybFoam`` solves with OpenFOAM's operators, as the utility; ``backend: NeoN``
with NeoN's, on the executor of the case (the region's ``controlDict.yaml``, else
``controlDict``), for a Phi fixed somewhere (no reference cell). ``solve_region`` is a
module global so tests can monkeypatch it.
"""

from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional

import pybFoam as pyf
from pybFoam import fvc, fvm, fvScalarMatrix, surfaceScalarField, volScalarField, volVectorField
from pydantic import BaseModel

from neofoam.framework.initialization import InitStep
from neofoam.framework.tools import Tool
from neofoam.io import region_file

from ._potential_flow_neon import _neon_runtime, _solve_potential_flow
from .registry import register_tool
from .split_mesh_regions import regions_of

CONTROLS = "potentialFlow"
FIXED_VALUE = "fixedValue"
ZERO_GRADIENT = "zeroGradient"


class PotentialFoamStep(BaseModel):
    """Solve the potential flow of ``U``, per region after splitMeshRegions."""

    tool: Literal["potentialFoam"]
    regions: Optional[list[str]] = None
    """The mesh regions to solve; default: those splitMeshRegions wrote, else the mesh."""
    pName: str = "p"
    """The pressure whose fixed-value patches fix the velocity potential, as ``-pName``."""
    writephi: bool = False
    """Write the corrected face flux ``phi`` too, as ``-writephi``."""
    backend: Literal["pybFoam", "NeoN"] = "pybFoam"
    """Solve with OpenFOAM's operators, or with NeoN's on the case's executor."""


potentialFoamTool = Tool("potentialFoam", produces_mesh=False)


def _patch_types(field: Any, fixed: str, free: str) -> list[str]:
    """Per patch, ``fixed`` where ``field`` fixes its value, else ``free``."""
    return [fixed if field.fixesValue(i) else free for i in range(len(field.boundaryFieldRef()))]


def _read_if_present(mesh: Any, name: str, dimensions: Any, patch_types: list[str]) -> Any:
    """The scalar field ``name`` of the start time, else zero with ``patch_types``."""

    def zero() -> Any:
        # registered under its own name: the field read_field makes is ``name``
        value = pyf.dimensionedScalar(pyf.Word(name), dimensions, 0.0)
        return volScalarField.uniform(f"{name}Default", mesh, value, patch_types)

    return volScalarField.read_field(mesh, name, default=zero)


class PotentialFlowFields(NamedTuple):
    """The OpenFOAM fields of a potential-flow solve, as createFields.H makes them."""

    velocity: Any
    flux: Any
    pressure: Any
    potential: Any


def start_fields(mesh: Any, p_name: str) -> PotentialFlowFields:
    """The fields the potential-flow solve on ``mesh`` starts from, as createFields.H.

    Use it before either backend solves: ``U`` is read and its cells zeroed, ``phi`` is
    its face flux. The pressure ``p_name`` is read when its file is there, else fixed
    where ``U`` is not; ``Phi`` is fixed where the pressure is and zero-gradient
    elsewhere, or read when its file is there.

    Example::

        fields = start_fields(mesh, "p_rgh")
    """
    velocity = volVectorField.read_field(mesh, "U")
    # as U = dimensionedVector(Zero): the cells, and the patches that do not fix U
    velocity.assign(velocity * 0.0)
    flux = surfaceScalarField(pyf.Word("phi"), fvc.flux(velocity))
    pressure = _read_if_present(
        mesh, p_name, pyf.dimVelocity**2, _patch_types(velocity, ZERO_GRADIENT, FIXED_VALUE)
    )
    potential = _read_if_present(
        mesh,
        "Phi",
        pyf.dimLength * pyf.dimVelocity,
        _patch_types(pressure, FIXED_VALUE, ZERO_GRADIENT),
    )
    return PotentialFlowFields(velocity, flux, pressure, potential)


def _controls(fv_solution: Path) -> Any:
    """The ``potentialFlow`` block of ``fv_solution``; empty without one."""
    solution = pyf.dictionary.read(str(fv_solution))
    return solution.subDict(CONTROLS) if solution.isDict(CONTROLS) else pyf.dictionary()


def _correct_flux(mesh: Any, flux: Any, potential: Any, fv_solution: Path) -> None:
    """Solve for ``potential`` and take its flux off ``flux``, in the non-orthogonal loop."""
    control = pyf.pisoControl(mesh, pyf.Word(CONTROLS))
    ref_cell, ref_value = pyf.setRefCell(potential, _controls(fv_solution))
    mesh.setFluxRequired(pyf.Word("Phi"))
    unity = pyf.dimensionedScalar(pyf.Word("1"), pyf.dimless, 1.0)
    while control.correctNonOrthogonal():
        potential_eqn = fvScalarMatrix(fvm.laplacian(unity, potential) - fvc.div(flux))
        potential_eqn.setReference(ref_cell, ref_value, False)
        potential_eqn.solve()
        if control.finalNonOrthogonalIter():
            flux.assign(flux - potential_eqn.flux())


def solve_potential_flow(mesh: Any, fv_solution: Path, p_name: str, writephi: bool) -> None:
    """Solve the potential flow on ``mesh`` with pybFoam; write ``U``, and ``phi`` if ``writephi``.

    Use it for one mesh (region) whose start time holds ``U``; ``fv_solution`` is that
    mesh's fvSolution, whose ``Phi`` solver and ``potentialFlow`` block it reads.
    :func:`solve_region` picks it or the NeoN backend.

    Example::

        solve_potential_flow(mesh, Path("system/air/fvSolution"), "p_rgh", writephi=True)
    """
    velocity, flux, pressure, potential = start_fields(mesh, p_name)
    pyf.adjustPhi(flux, velocity, pressure)
    _correct_flux(mesh, flux, potential, fv_solution)
    velocity.assign(fvc.reconstruct(flux))
    velocity.correctBoundaryConditions()
    pyf.write(velocity)
    if writephi:
        pyf.write(flux)


def _solve_on_neon(time: Any, region: Optional[str], cfg: PotentialFoamStep) -> None:
    """Solve the potential flow of ``region`` on NeoN, on the case's executor."""
    runtime = _neon_runtime(time, region)
    fields = start_fields(runtime.mesh, cfg.pName)
    if fields.potential.needReference():
        # the pressure needs one too, and NeoN has no adjustPhi for its flux
        raise ValueError(
            f"preprocess.potentialFoam: {cfg.pName} fixes no patch, so Phi needs a "
            "reference cell, which the NeoN backend does not set; use backend pybFoam"
        )
    _solve_potential_flow(runtime, fields.velocity, fields.potential, fields.flux, cfg.writephi)


def solve_region(time: Any, region: Optional[str], cfg: PotentialFoamStep) -> None:
    """Solve the potential flow of ``region``, ``None`` for the case's mesh, on ``cfg.backend``.

    Use it for one mesh of the case at ``time``; the tool calls it per region.

    Example::

        solve_region(time, "air", PotentialFoamStep(tool="potentialFoam", pName="p_rgh"))
    """
    if cfg.backend == "NeoN":
        _solve_on_neon(time, region, cfg)
        return
    mesh = pyf.createMesh(time, region=region) if region else pyf.createMesh(time)
    fv_solution = region_file("system/fvSolution", region or "region0")
    solve_potential_flow(mesh, fv_solution, cfg.pName, cfg.writephi)


@potentialFoamTool.build
def _build_potential(cfg: PotentialFoamStep) -> list[InitStep]:
    def run(ctx: dict[str, Any]) -> None:
        regions = regions_of(cfg.regions, ctx.get("_prev_mesh"))
        for region in regions if regions is not None else [None]:
            solve_region(ctx["_foam_time"], region, cfg)

    return [InitStep(name="preprocess.potentialFoam", initializer=run)]


register_tool(potentialFoamTool)
