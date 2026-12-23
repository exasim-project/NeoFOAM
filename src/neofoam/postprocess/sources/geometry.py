# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Geometry adapters: the cells, a sampled surface, one boundary patch, a set of points.

Every adapter satisfies the protocol its dataset declares —
:class:`~neofoam.postprocess.node.InternalMesh`,
:class:`~neofoam.postprocess.node.BoundaryMesh`,
:class:`~neofoam.postprocess.node.SurfaceMesh` or
:class:`~neofoam.postprocess.node.SetGeometry` — and all but the two cell adapters
also satisfy :class:`~neofoam.postprocess.node.SamplingGeometry` — they can
interpolate a *registered field name* onto their elements, so a node never
learns which one it is working on. :class:`CellGeometry` and
:class:`NeoNCellGeometry` need nothing but an fvMesh-shaped object, and differ
only in where they put the numbers (host, or a NeoN executor); the others build
a pybFoam ``sampledSurface`` or ``sampledSet``, which are host-only, except
:class:`NeoNPatchGeometry`, a NeoN field's patch read off its own mesh.
"""

from __future__ import annotations

import atexit
from collections.abc import Mapping
from typing import Any

import numpy as np
import pybFoam as pyf
from pybFoam import sampling

from neofoam.postprocess._reduce import reduce_sum

#: The interpolation a patch is sampled with: it hands back the patch's own
#: boundary values instead of interpolating them from the adjacent cells.
_PATCH_INTERPOLATION = "cell"

#: The interpolation sample points are sampled with: a point that lands on a wall
#: then carries the boundary condition and not the adjacent cell's value.
_POINT_INTERPOLATION = "cellPoint"

#: pybFoam volume-field class -> the suffix of its sampling functions.
_SAMPLER_KINDS = {pyf.volScalarField: "Scalar", pyf.volVectorField: "Vector"}


def _patch_names(mesh: Any) -> list[str]:
    """The mesh's boundary patch names, by index (iterating fvBoundaryMesh crashes nanobind)."""
    boundary = mesh.boundary()
    return [str(boundary[index].name()) for index in range(len(boundary))]


def is_neon_field(field: Any) -> bool:
    """Whether a registered field is a NeoN one (a pybFoam field has no ``internal_vector``)."""
    return hasattr(field, "internal_vector")


def _host(vector: Any) -> np.ndarray[Any, Any]:
    """A NeoN vector as host numpy."""
    return np.asarray(vector.copy_to_host())


def _sample(
    target: Any, sampler: str, fields: Mapping[str, Any], scheme: str, name: str
) -> np.ndarray[Any, Any]:
    """Interpolate the registered field *name* onto *target* with ``<sampler><kind>``."""
    if name not in fields:
        raise KeyError(
            f"postProcess: field {name!r} is not registered; available: {sorted(fields)}"
        )
    field = fields[name]
    kind = next((suffix for cls, suffix in _SAMPLER_KINDS.items() if isinstance(field, cls)), None)
    if kind is None:
        raise TypeError(
            f"postProcess: cannot sample {name!r}; {type(field).__name__} is not one of "
            f"{sorted(cls.__name__ for cls in _SAMPLER_KINDS)}"
        )
    interpolator = getattr(sampling, f"interpolation{kind}").New(pyf.Word(scheme), field)
    return np.asarray(getattr(sampling, f"{sampler}{kind}")(target, interpolator))


class CellGeometry:
    """Cell centres and volumes, duck-typed over a pybFoam-like fvMesh.

    The geometry of :class:`~neofoam.postprocess.sources.fields.InternalField` for a
    pybFoam field, and the one adapter that touches no pybFoam symbol: it calls
    ``C()`` and ``V()`` on whatever mesh it is handed, so a fake mesh is enough
    to exercise it. It has no ``sample``, which is what makes
    ``field("p") | Sample(field="U")`` a named error instead of a crash::

        CellGeometry(ctx.mesh).volumes().sum()  # the mesh volume
    """

    def __init__(self, mesh: Any) -> None:
        self._mesh = mesh

    def positions(self) -> np.ndarray[Any, Any]:
        """Cell centres, shape ``(n, 3)``."""
        return np.asarray(self._mesh.C().internalField())

    def volumes(self) -> np.ndarray[Any, Any]:
        """Cell volumes, shape ``(n,)``."""
        return np.asarray(self._mesh.V())


class NeoNCellGeometry:
    """Cell centres and volumes as NeoN vectors on one executor.

    The geometry a NeoN volume field is post-processed on: a kernel call needs
    every array on the executor its values live on, so the mesh's ``C()`` and
    ``V()`` — which are host data even on a NeoN run — are copied there once.
    Build it through :func:`neon_cell_geometry`, which keeps the copy for the
    rest of the run; construct it directly only to pin a second executor::

        neon_cell_geometry(ctx.mesh, field.internal_vector().exec()).volumes()
    """

    def __init__(self, mesh: Any, executor: Any) -> None:
        import neon  # noqa: PLC0415  # NeoN is only needed on the NeoN path

        _ensure_kokkos()
        centres = np.asarray(mesh.C().internalField())
        self._positions = neon.VectorVector(executor, [neon.Vec3(*centre) for centre in centres])
        self._volumes = neon.ScalarVector(executor, np.asarray(mesh.V(), dtype=float))

    def positions(self) -> Any:
        """Cell centres as a NeoN ``VectorVector``."""
        return self._positions

    def volumes(self) -> Any:
        """Cell volumes as a NeoN ``ScalarVector``."""
        return self._volumes


#: The cell geometry already mirrored onto an executor, by mesh and executor.
#: Post-processing runs on a static mesh, so the copy is made once per run and
#: not per write step; a mesh that moved would need this dropped. The mesh is
#: kept beside its geometry: the key is the mesh's address, which another object
#: could take over once the mesh is collected.
_NEON_CELL_GEOMETRIES: dict[tuple[int, str], tuple[Any, NeoNCellGeometry]] = {}


def _ensure_kokkos() -> None:
    """Initialize NeoN/Kokkos if no NeoN solver has done so yet.

    A host solver (``incompressibleFluid``) can feed a NeoN-path pipeline without
    ever starting NeoN; since Kokkos 5.1 creating a NeoN vector then aborts the
    process ("execution space is being constructed before initialize()").
    """
    from neofoam.solver.neon_runtime import ensure_neon_initialized  # noqa: PLC0415

    ensure_neon_initialized(["neofoam-postprocess"])


def neon_cell_geometry(mesh: Any, executor: Any) -> NeoNCellGeometry:
    """The cells of *mesh* on *executor*, built on first use and kept afterwards."""
    key = (id(mesh), repr(executor))
    cached = _NEON_CELL_GEOMETRIES.get(key)
    if cached is None:
        # Kokkos' finalize, registered on initialization, has to come first: atexit runs
        # last-registered-first, and a vector still held here after Kokkos::finalize
        # aborts the process. So the first entry has the cache dropped at exit before it.
        _ensure_kokkos()
        if not _NEON_CELL_GEOMETRIES:
            atexit.register(_NEON_CELL_GEOMETRIES.clear)
        cached = (mesh, NeoNCellGeometry(mesh, executor))
        _NEON_CELL_GEOMETRIES[key] = cached
    return cached[1]


class SurfaceGeometry:
    """Face centres and areas of a sampled surface, plus the interpolation onto it.

    What a surface source hands its nodes: :meth:`positions` are the face
    centres, :meth:`face_area_magnitudes` the face areas (so ``| Area() |
    Sum()`` is the cut area), and :meth:`sample` interpolates a registered field
    onto those faces. Holding the field registry here is what keeps
    :class:`~neofoam.postprocess.sources.sampling.Sample` free of a live mesh — a
    pipeline is declared once and re-resolved every time step::

        SurfaceGeometry(surface, ctx.fields, "cellPoint").sample("U")
    """

    def __init__(self, surface: Any, fields: Mapping[str, Any], scheme: str) -> None:
        self._surface = surface
        self._fields = fields
        self._scheme = scheme

    def positions(self) -> np.ndarray[Any, Any]:
        """Face centres, shape ``(n, 3)``."""
        return np.asarray(self._surface.Cf())

    def face_areas(self) -> np.ndarray[Any, Any]:
        """Face area vectors, shape ``(n, 3)``."""
        return np.asarray(self._surface.Sf())

    def face_area_magnitudes(self) -> np.ndarray[Any, Any]:
        """Face areas, shape ``(n,)``."""
        return np.asarray(self._surface.magSf())

    def total_area(self) -> float:
        """The area of the whole surface."""
        return float(self._surface.area())

    def sample(self, name: str) -> np.ndarray[Any, Any]:
        """Interpolate the registered field *name* onto the face centres."""
        return _sample(self._surface, "sampleOnFaces", self._fields, self._scheme, name)


def _global_face_count(surface: Any) -> int:
    """How many faces a sampled surface has over all ranks; its own, in serial.

    Decomposed, a valid patch legitimately has no face on some ranks — one side of
    a box is owned by a few subdomains and absent from the rest — so local
    emptiness says nothing. Only a patch that samples nothing *anywhere* is the
    unusable one. The reduction is collective, so it has to be reached by every
    rank and not only by those about to complain (R6).
    """
    local = float(np.asarray(surface.magSf()).size)
    return int(reduce_sum(np.array([local]))[0])


class PatchGeometry(SurfaceGeometry):
    """One boundary patch of an fvMesh, as a sampled surface.

    The geometry of :class:`~neofoam.postprocess.sources.fields.PatchField` — use it for
    a table over a wall or an inlet, where the measure is the face area and
    :class:`~neofoam.postprocess.nodes.aggregators.SurfIntegrate` is the aggregator.
    pybFoam binds no ``boundaryField()`` accessor, so a patch is a
    ``sampledSurface`` of type ``patch`` with the config frozen
    (``triangulate=False``, ``cell`` interpolation, so a row is a face of the
    mesh and the sampled values are the patch's own boundary values). The
    surface is built once, at construction, and an unknown patch name — or one
    that samples no face on any rank — raises there::

        PatchGeometry(ctx.mesh, "movingWall", ctx.fields).total_area()
    """

    def __init__(self, mesh: Any, patch_name: str, fields: Mapping[str, Any]) -> None:
        available = _patch_names(mesh)
        if patch_name not in available:
            raise KeyError(
                f"postProcess: patch {patch_name!r} is not on the mesh; available: {available}"
            )
        spec = sampling.SampledPatchConfig(patches=[patch_name], triangulate=False)
        surface = sampling.sampledSurface.New(pyf.Word(patch_name), mesh, spec.to_foam_dict())
        surface.update()
        # sampledPatch drops a patch it cannot sample (an ``empty`` one) with a
        # debug message only, and every row of the table would then read zero.
        if _global_face_count(surface) == 0:
            raise ValueError(
                f"postProcess: patch {patch_name!r} samples no face on any rank — an "
                f"'empty' patch carries no data to post-process"
            )
        super().__init__(surface, fields, _PATCH_INTERPOLATION)


class NeoNPatchGeometry:
    """One boundary patch of a NeoN field's mesh: its faces' centres and areas, on the host.

    The geometry of :class:`~neofoam.postprocess.sources.fields.PatchField` for a NeoN
    field, which never reaches the OpenFOAM registry a ``sampledSurface`` reads. NeoN
    keeps a field's boundary values flat in patch order, so the patch is a slice of
    them, :attr:`faces`; :meth:`sample` hands back a field's own values there (a
    patch's values, as ``cell`` interpolation does on the pybFoam path). An unknown
    patch name raises::

        NeoNPatchGeometry(ctx.mesh, "outlet", ctx.fields, ctx.fields["T"].mesh()).total_area()
    """

    def __init__(
        self, mesh: Any, patch_name: str, fields: Mapping[str, Any], neon_mesh: Any
    ) -> None:
        available = _patch_names(mesh)
        if patch_name not in available:
            raise KeyError(
                f"postProcess: patch {patch_name!r} is not on the mesh; available: {available}"
            )
        index = available.index(patch_name)
        self.boundary = neon_mesh.boundary_mesh()
        offset = self.boundary.offset()
        self.faces = slice(int(offset[index]), int(offset[index + 1]))
        self._fields = fields

    def positions(self) -> np.ndarray[Any, Any]:
        """Face centres, shape ``(n, 3)``."""
        return _host(self.boundary.face_centers())[self.faces]

    def face_areas(self) -> np.ndarray[Any, Any]:
        """Face area vectors, shape ``(n, 3)``."""
        return _host(self.boundary.face_normals())[self.faces]

    def face_area_magnitudes(self) -> np.ndarray[Any, Any]:
        """Face areas, shape ``(n,)``."""
        return _host(self.boundary.face_areas())[self.faces]

    def total_area(self) -> float:
        """The area of the patch, over all ranks."""
        return float(reduce_sum(np.array([self.face_area_magnitudes().sum()]))[0])

    def sample(self, name: str) -> np.ndarray[Any, Any]:
        """The registered NeoN field *name*'s values on the patch faces."""
        return _host(self._fields[name].boundary_data_value())[self.faces]


class PointGeometry:
    """The sample points of a pybFoam ``sampledSet`` — positions and distances, no measure.

    The geometry of :class:`~neofoam.postprocess.sources.fields.LineField`: a probe has
    no area or volume, so it offers neither and the measure-weighted
    aggregators reject it by name — reduce it with
    :class:`~neofoam.postprocess.nodes.aggregators.Mean` or write every point with
    :class:`~neofoam.postprocess.nodes.rows.Rows`. OpenFOAM drops the points of the
    spec that fall outside the mesh, so :meth:`positions` may be shorter than the
    spec asked for::

        PointGeometry(ctx.mesh, spec.to_foam_dict(), "profile", ctx.fields).positions()
    """

    def __init__(self, mesh: Any, set_dict: Any, name: str, fields: Mapping[str, Any]) -> None:
        # The sampledSet keeps a reference to the search engine, so it has to
        # outlive this constructor.
        self._search = sampling.meshSearch(mesh)
        self._set = sampling.sampledSet.New(pyf.Word(name), mesh, self._search, set_dict)
        self._fields = fields

    def positions(self) -> np.ndarray[Any, Any]:
        """Sample points, shape ``(n, 3)``."""
        return np.asarray(self._set.points())

    def distance(self) -> np.ndarray[Any, Any]:
        """Distance along the set, shape ``(n,)``."""
        return np.asarray(self._set.distance())

    def sample(self, name: str) -> np.ndarray[Any, Any]:
        """Interpolate the registered field *name* at the sample points.

        A NeoN field never reaches the OpenFOAM registry an interpolation reads, so a
        point takes the value of the cell it lies in, as OpenFOAM's ``probes`` do.
        """
        if is_neon_field(self._fields.get(name)):
            return _host(self._fields[name].internal_vector())[np.asarray(self._set.cells())]
        return _sample(self._set, "sampleSet", self._fields, _POINT_INTERPOLATION, name)
