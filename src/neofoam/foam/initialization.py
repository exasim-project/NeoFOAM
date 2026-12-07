# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM-specific initialization helpers."""

import importlib.util
import threading
from pathlib import Path
from typing import Any, Optional, Type

import pybFoam as pyf

from neofoam import mpi
from neofoam import neofoam_bindings as nfb
from neofoam.framework.initialization import InitStep, field, lazy, model
from neofoam.io.dictread import Value, read_toplevel
from neofoam.io.mesh_region import region_path
from neofoam.lifecycle import keep_alive

_ARG_LISTS = threading.Lock()


def arg_list(argv: list[str]) -> Any:
    """``pybFoam.argList(argv)``; the process's first argList alone writes its JobInfo.

    Use it wherever a solver builds its argList: each region of a multiRun builds
    one, on threads of one process, while OpenFOAM keeps one ``Foam::jobInfo`` per
    process (a later argList's entries would each warn, "already exists in
    dictionary JobInfo"). The argLists are built one at a time; nothing else of
    OpenFOAM's process-wide state is guarded (``Time`` and mesh construction run
    concurrently), and an argList's destructor ends some of it, so a caller with
    threads keeps every argList until all threads have ended (``run_participants``).
    An argList made while MPI is initialized is kept until MPI is finalized at exit
    (:mod:`neofoam.mpi`): it would finalize MPI as it is destroyed.

    Example::

        arguments = arg_list(["incompressibleFluidNeoN"])
    """
    # without mpi4py no communicator outlives the argList: OpenFOAM may own MPI then
    if "-parallel" in argv and importlib.util.find_spec("mpi4py") is not None:
        mpi.initialize()
    with _ARG_LISTS:
        arguments = nfb.keep_job_info(lambda: pyf.argList(argv))
    if mpi.is_initialized():
        mpi.initialize()  # also an MPI a library's import started is finalized there
        keep_alive(arguments)
    return arguments


def create_arglist(argv: list[str]) -> InitStep:
    """The ``Foam::argList`` — under ``-parallel``, the MPI session itself.

    A *model* so the Context keeps it alive for the whole run: ``pyf.Time`` only
    holds a raw reference to it, and ``~argList`` calls MPI_Finalize.
    """

    def create(_context: dict[str, Any]) -> Any:
        return arg_list(argv)

    return model("foam_arglist", create=create)


def create_runtime() -> InitStep:
    def create(context: dict[str, Any]) -> Any:
        return pyf.Time(context["models.foam_arglist"])

    return lazy("runtime", create=create, depends_on=["models.foam_arglist"])


#: Every OpenFOAM topology-changing (refining) ``dynamicFvMesh`` carries it in its
#: name: ``dynamicRefineFvMesh``, ``dynamicRefineBalancedFvMesh``.
_REFINEMENT_MESH_MARKER = "Refine"


def _refinement_mesh_type(case: Path, mesh_region: str = "region0") -> Optional[str]:
    """The topology-changing ``dynamicFvMesh`` type *case*'s mesh region selects, else ``None``."""
    kind = read_toplevel(_dynamic_mesh_dict(case, mesh_region), "dynamicFvMesh")
    if not isinstance(kind, Value) or _REFINEMENT_MESH_MARKER not in kind.text:
        return None
    return kind.text


def _dynamic_mesh_dict(case: Path, mesh_region: str) -> Path:
    """The ``dynamicMeshDict`` of *case*'s mesh region."""
    return region_path(case / "constant", mesh_region) / "dynamicMeshDict"


def refuse_mesh_refinement(case_dir: Path = Path("."), mesh_region: str = "region0") -> None:
    """Refuse a case whose ``dynamicFvMesh`` refines cells, before anything is built.

    Mesh *motion* is supported, adaptive refinement is not: nothing downstream
    reacts to cells appearing and disappearing, so an AMR case would silently solve
    on the initial topology. Call it as the *first* statement of a solver's ``mesh``
    init step, ahead of every ``context[...]`` lookup, so the case is refused before
    the argList, ``Foam::Time`` and mesh are constructed (:func:`create_mesh` does).
    ``mesh_region``: the case's mesh region (a multiRun region).
    """
    refinement = _refinement_mesh_type(case_dir, mesh_region)
    if refinement is not None:
        raise NotImplementedError(
            f"adaptive mesh refinement is not implemented: constant/dynamicMeshDict "
            f"selects dynamicFvMesh {refinement}, which changes the mesh topology "
            f"during the run. Refusing rather than solving on the initial mesh."
        )


def new_mesh(
    arglist: Any, runtime: Any, case_dir: Path = Path("."), mesh_region: str = "region0"
) -> Any:
    """The case mesh: a moving ``dynamicFvMesh`` when the case asks for one.

    Mirrors ``createDynamicFvMesh.H``, but branches on the dictionary rather than
    letting ``dynamicFvMesh::New`` fall back to a ``staticFvMesh``, so the
    static-mesh path stays on exactly the code it has always run. Call it behind
    :func:`refuse_mesh_refinement` (:func:`create_mesh` does). ``case_dir``: the case
    ``runtime`` runs; ``mesh_region``: its mesh region (a multiRun region).
    """
    if not _dynamic_mesh_dict(case_dir, mesh_region).is_file():
        return pyf.fvMesh(runtime, region=mesh_region)
    if mesh_region == "region0":
        return pyf.dynamicFvMesh.New(arglist, runtime)
    io = pyf.IOobject(mesh_region, runtime.timeName(), runtime, pyf.IOobject.MUST_READ)
    return pyf.dynamicFvMesh.New(io)


def create_mesh() -> InitStep:
    """The ``mesh`` init step — see :func:`new_mesh` for what it selects."""

    def create(context: dict[str, Any]) -> Any:
        # First, so an AMR case is refused before the context resolves the argList
        # and Foam::Time it would be built on.
        refuse_mesh_refinement()
        return new_mesh(context["models.foam_arglist"], context["runtime"])

    return lazy("mesh", create=create, depends_on=["runtime", "models.foam_arglist"])


def create_time_mesh(argv: list[str]) -> list[InitStep]:
    return [create_arglist(argv), create_runtime(), create_mesh()]


def read_vol_field(field_type: Type[Any], name: str) -> InitStep:
    def create(context: dict[str, Any]) -> Any:
        return field_type.read_field(context["mesh"], name)

    return field(name, create=create, depends_on=["mesh"])
