# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""One-role-per-process worker for the NeoN turbulence tests that need OpenFOAM.

pybFoam and NeoN both hang state off the global OpenFOAM ``objectRegistry``, so a
single process that constructs several ``Foam::Time`` objects (mesh generation,
the pybFoam reference read, the NeoN subject read) corrupts that registry and
segfaults intermittently. Each role here therefore runs in its own fresh process
— exactly **one** ``Foam::Time`` per process — and hands its result to the parent
through a ``.npy`` file. The parents only build the case (see :mod:`_parity_case`),
orchestrate subprocesses and compare arrays; they never build a model.

Roles (``python _parity_worker.py <role> <case_dir>``):

* ``mesh``      — generate the block mesh only, for a case that ships its own ``0``
  fields. Seeded random fields are written by the case itself
  (:data:`~_parity_case.SEEDED_TURBULENCE`), so both backends read the same bytes.
* ``reference`` — build the trusted pybFoam turbulence model, advance one
  ``correct`` step, write ``reference_<field>.npy`` for each of :data:`COMPARE_FIELDS`.
* ``subject``   — build the pure-Python NeoN ModelSpec model, advance one
  ``correct`` step, write ``subject_<field>.npy`` for each field it owns.
* ``subject_fb`` — build the pybFoam-fallback handle and run its op, writing
  ``subject_fb_nut.npy``.
* ``near_wall_dist`` — build the native NeoN closure and write its near-wall
  distance, split per boundary patch, to ``near_wall_dist.npz``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from pybFoam.turbulence import singlePhaseTransportModel

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.turbulence.config import TurbulencePropertiesConfig
from neofoam.turbulence.fallback import OpenFOAMTurbulenceModel
from neofoam.turbulence.selection import select_turbulence_model

os.environ.setdefault("FOAM_SIGFPE", "false")

# The single time step both backends advance (matches controlDict deltaT).
DELTA_T = 5.0e-5


def role_mesh(case: Path) -> None:
    """Generate the block mesh, leaving the case's own ``0`` fields untouched."""
    time = pyf.Time(str(case.parent), case.name)
    block_dict = pyf.dictionary.read(str(case / "system" / "blockMeshDict"))
    pyf.meshing.generate_blockmesh(time, block_dict, False, "constant")


# The fields compared cell-by-cell between the two backends after one ``correct``
# step. ``nut`` is universal (every model defines an eddy viscosity); ``k`` /
# ``epsilon`` are the closure's transport unknowns (absent for ``laminar``) — saved
# only when the model actually owns them, so both the derived viscosity *and* the
# transport solutions themselves are checked.
COMPARE_FIELDS = ("nut", "k", "epsilon", "nuTilda", "omega")


def role_reference(case: Path) -> None:
    """pybFoam turbulence model, one ``correct`` step → ``reference_<field>.npy``."""
    of_time = pyf.Time(str(case.parent), case.name)
    of_mesh = pyf.fvMesh(of_time)
    U = pyf.volVectorField.read_field(of_mesh, "U")
    phi = pyf.createPhi(U)
    transport = singlePhaseTransportModel(U, phi)
    of_model = OpenFOAMTurbulenceModel(U, phi, transport).build()
    of_model.correct()

    for name in COMPARE_FIELDS:
        registered = pyf.volScalarField.from_registry(of_mesh, name)
        if registered is not None:
            np.save(case / f"reference_{name}.npy", np.asarray(registered.internalField()))
        elif name == "nut":
            # laminar registers no nut; its nut() is a fresh (non-const) zero tmp, so
            # .ref() is valid here — unlike a RAS model's const nut() tmp above.
            np.save(
                case / "reference_nut.npy",
                np.asarray(of_model.nut().ref().internalField()),
            )


def role_subject(case: Path) -> None:
    """NeoN ModelSpec model, one ``correct`` step → ``subject_<field>.npy``."""
    nn.initialize(["neon"])

    cfg = TurbulencePropertiesConfig.load(case_dir=str(case))

    # The NeoN linear solve reads the fvSolution / fvSchemes dicts off the
    # Foam::Time registry; Foam::Time keeps a *raw* reference to the argList, so
    # both must stay alive for the whole solve (the two-arg Time(rootPath, case)
    # constructor doesn't wire that environment and segfaults inside solve()).
    arg_list = pyf.argList(["subject", "-case", str(case)])
    neon_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(neon_time)
    rt.fv_schemes_dict = nfb.map_fv_schemes(rt.fv_schemes_dict)
    solvers = rt.fv_solution_dict.subDict("solvers")
    for solver_name in (
        "k",
        "epsilon",
        "kFinal",
        "epsilonFinal",
        "nuTilda",
        "nuTildaFinal",
        "omega",
        "omegaFinal",
    ):
        if solvers.contains(solver_name):
            solvers.insert_dict(solver_name, nfb.map_fv_solution(solvers.subDict(solver_name)))
    rt.dt = DELTA_T

    U_neon = nfb.read_vector_volume_field(rt, "U")
    phi_neon = nfb.create_phi(rt, "U")
    nu = nfb.create_uniform_volume_field(rt, "nu", nfb.read_transport_viscosity(rt))
    turbulence = select_turbulence_model(cfg, fallback=False, runtime=rt, nu=nu, case_dir=case)
    turbulence.validate(U_neon)
    turbulence.correct(U_neon, phi_neon, rt)

    for name in COMPARE_FIELDS:
        try:
            field = turbulence.field(name)
        except KeyError:
            continue  # the model does not own this field (e.g. laminar has no k)
        np.save(
            case / f"subject_{name}.npy",
            np.asarray(field.internal_vector().copy_to_host()),
        )


def role_subject_fb(case: Path) -> None:
    """pybFoam-fallback handle via ``select(fallback=True)``, one op step → ``subject_fb_nut.npy``.

    Builds the model the way ``incompressibleFluid`` does — the merged-family
    :func:`select_turbulence_model` with ``fallback=True`` returns a
    :class:`FallbackHandle` whose ``.operations`` is the model file's
    ``fallback=True`` ``correct`` op. Running that op advances the wrapped pybFoam
    model's ``nut``. Because the fallback *is* pybFoam, this equals the reference —
    the point is to prove the handle + op-dispatch wiring actually advances ``nut``,
    not that two engines agree.
    """
    of_time = pyf.Time(str(case.parent), case.name)
    of_mesh = pyf.fvMesh(of_time)
    U = pyf.volVectorField.read_field(of_mesh, "U")
    phi = pyf.createPhi(U)
    transport = singlePhaseTransportModel(U, phi)
    cfg = TurbulencePropertiesConfig.load(case_dir=str(case))

    handle = select_turbulence_model(
        cfg, fallback=True, case_dir=str(case), U=U, phi=phi, transport=transport
    ).build()
    # The solver resolves the handle from ctx.models["turbulence"]; the fallback op
    # calls its no-arg correct().
    ctx = Context(fields={}, models={"turbulence": handle})
    for op in handle.operations:
        op.run(ctx)

    registered = pyf.volScalarField.from_registry(of_mesh, "nut")
    if registered is not None:
        np.save(case / "subject_fb_nut.npy", np.asarray(registered.internalField()))
    else:
        # laminar registers no nut; nut() is a fresh non-const zero tmp.
        np.save(
            case / "subject_fb_nut.npy",
            np.asarray(handle.nut().ref().internalField()),
        )


def role_near_wall_dist(case: Path) -> None:
    """Build the NeoN closure → ``near_wall_dist.npz`` (one array per patch).

    Reaching the closure's build at all is the regression this role serves: the
    case's ``fvSchemes`` carries no ``wallDist`` block.
    """
    nn.initialize(["neon"])

    cfg = TurbulencePropertiesConfig.load(case_dir=str(case))
    # Foam::Time keeps a raw reference to the argList and the NeoN runtime a raw
    # reference to the Time, so all three stay bound (see role_subject).
    arg_list = pyf.argList(["near_wall_dist", "-case", str(case)])
    neon_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(neon_time)
    rt.fv_schemes_dict = nfb.map_fv_schemes(rt.fv_schemes_dict)

    U_neon = nfb.read_vector_volume_field(rt, "U")
    nu = nfb.create_uniform_volume_field(rt, "nu", nfb.read_transport_viscosity(rt))
    turbulence = select_turbulence_model(cfg, fallback=False, runtime=rt, nu=nu, case_dir=case)
    turbulence.validate(U_neon)

    # The closure's own near-wall distance model — the exact object its epsilon /
    # nutk wall functions read through the BoundaryContext. Reached through the
    # handle's Context because the handle exposes fields, not models.
    near_wall_dist = turbulence._ctx.models["kEpsilon_nearWallDist"]
    values = np.asarray(near_wall_dist.boundary_data_value().copy_to_host())

    # Boundary values are stored flat in patch order (what constructFrom writes), so
    # the OpenFOAM patch sizes split them back into named patches. The boundary mesh
    # is indexed, not iterated: pybFoam's fvBoundaryMesh.__iter__ aborts the process.
    boundary = rt.mesh.boundary()
    per_patch = {}
    start = 0
    for patch_id in range(len(boundary)):
        patch = boundary[patch_id]
        end = start + patch.size()
        per_patch[str(patch.name())] = values[start:end]
        start = end
    np.savez(case / "near_wall_dist.npz", **per_patch)


_ROLES = {
    "mesh": role_mesh,
    "reference": role_reference,
    "subject": role_subject,
    "subject_fb": role_subject_fb,
    "near_wall_dist": role_near_wall_dist,
}


def main() -> None:
    role, case_dir = sys.argv[1], Path(sys.argv[2])
    _ROLES[role](case_dir)
    # The role's result is already flushed to its .npy file. NeoN/Kokkos + OpenFOAM
    # teardown at normal interpreter exit is fragile (Kokkos finalize segfaults after
    # a solve), so skip atexit entirely with a hard, successful exit — a crash *here*
    # would otherwise mark the whole subprocess failed even though its work succeeded.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
