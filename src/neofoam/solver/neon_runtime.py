# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Process-wide NeoN (Kokkos) runtime initialization, and a NeoN run's mesh geometry and fields."""

import atexit
import gc
import os
import sys
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import neon._neon as nn  # NeoN Python bindings
import numpy as np

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.framework.coupling import FieldPort, Patch, register_state_handler
from neofoam.io import OF, BaseConfig, IOStrategy, read_section
from neofoam.solver.regions import ControlDictConfig as RegionsControlDictConfig
from neofoam.turbulence.native import NeoNHandle

_neon_initialized = False
_NEON_INIT = threading.Lock()


@IOStrategy(OF("system/controlDict"))
class NeoNControlConfig(BaseConfig):
    """The NeoN runtime keys of ``system/controlDict`` — today the executor alone.

    A top-level (sub-dict-free) slice of the case's ``controlDict``, co-owning the
    file with the solver's ``ControlDictConfig`` the way the ``courant`` /
    ``maxDeltaT`` model configs do. It is deliberately *not* a field on
    ``ControlDictConfig``: it is read by the shared NeoN runtime (the framework
    solver and the legacy ``neoPimpleFoam`` alike), and modelling one key keeps
    that read independent of the time-control entries. ``executor`` stays a plain
    ``str`` rather than a ``Literal``: the names are resolved by NeoFOAM's C++
    ``createExecutor``, and an unknown one must fail there — after it logged
    ``Creating Executor <name>`` — not at config validation.

    Declared on the ``incompressibleFluidNeoN`` spec, so it shows up in the
    solver's config schema; read through :func:`requested_executor`, or
    :func:`case_executor` for a region of a multiRun case.

    Example::

        executor        GPU;   // in system/controlDict
    """

    executor: str = "Serial"


def case_executor(case_dir: Path, region: Optional[str]) -> str:
    """NeoN executor a solver places the fields of the case in ``case_dir`` on.

    Use it in a solver that runs as a ``region`` of a multiRun case, ``None`` for a
    single-region case; :func:`requested_executor` reads the working directory's
    case alone. A region runs on the ``executor`` of its ``participants`` entry in
    the case's ``system/controlDict.yaml``, else on that file's ``executor`` when it
    names one. Otherwise, and for a
    single-region case, the ``executor`` entry of the case's ``system/controlDict``
    applies (``Serial`` without it): one entry for every region of the case.

    Example::

        executor = case_executor(Path("."), "solid")
    """
    if region is None or not RegionsControlDictConfig.get_default_path(case_dir).exists():
        return NeoNControlConfig.load(case_dir=case_dir).executor
    config = RegionsControlDictConfig.load(case_dir=case_dir)
    entry = config.participants.get(region)
    if entry is not None and entry.executor is not None:
        return entry.executor
    if config.executor is not None:
        return config.executor
    return NeoNControlConfig.load(case_dir=case_dir).executor


def requested_executor() -> str:
    """NeoN executor the solver places its fields on.

    Read from the ``executor`` entry of ``system/controlDict`` (``Serial``,
    ``CPU``, ``GPU`` or ``default``) via :class:`NeoNControlConfig` — the same
    entry the C++ solvers read. A case without the entry (a stock pimpleFoam
    case) falls back to the deterministic host executor ``Serial``. The case is
    the working directory, as for every other case file the solvers read. Use
    the ``-executor`` argument instead when driving the C++ solvers directly.

    Example::

        executor        GPU;   // in system/controlDict
    """
    return NeoNControlConfig.load().executor


def _gpu_init_report(error: BaseException) -> str:
    """The failed Kokkos GPU init, restated with the state that explains it."""
    seen_by_kokkos = "\n".join(
        f"{name}={os.environ.get(name, '<unset>')}"
        for name in ("CUDA_VISIBLE_DEVICES", "KOKKOS_VISIBLE_DEVICES")
    )
    return (
        f"NeoN (Kokkos) initialization failed on the GPU backend: {error}\n"
        f"requested executor: {requested_executor()} (system/controlDict)\n"
        f"{seen_by_kokkos}\n"
        "This NeoFOAM links a Kokkos compiled with the CUDA backend, and "
        "Kokkos::initialize brings up every compiled backend — so each rank takes a "
        "CUDA context (a few hundred MiB) even when the executor is Serial or CPU. "
        "The controlDict executor entry cannot switch that off. Ways out: see "
        "doc/reference/cli.rst, 'Executor selection and GPU initialization'.\n"
    )


def _finalize_neon() -> None:
    """Finalize Kokkos, but only after Python-owned NeoN objects are gone.

    ``atexit`` handlers run *before* the interpreter's final garbage collection,
    so calling ``nn.finalize()`` (``Kokkos::finalize()``) directly here races the
    teardown of any NeoN ``Vector`` / ``MeshAdapter`` still reachable at exit.
    The usual culprit is a failed solve: the exception it raised is kept in
    ``sys.last_*`` (and, on 3.11+, ``sys.last_exc``), whose traceback pins the
    frames — and thus the partially-built runtime and fields — alive. Those
    destructors then deallocate *after* ``Kokkos::finalize`` and Kokkos aborts the
    process (``host_abort``), which also clobbers the real init error in the log.

    Dropping the stored exception and forcing a collection destroys those objects
    first, so ``finalize`` (and its ginkgo executor-release hook) runs cleanly.
    """
    for _attr in ("last_traceback", "last_value", "last_type", "last_exc"):
        if hasattr(sys, _attr):
            setattr(sys, _attr, None)
    gc.collect()
    nn.finalize()


def ensure_neon_initialized(argv: list[str]) -> None:
    """Initialize NeoN/Kokkos once per process (idempotent, thread safe).

    Kokkos may only be initialized/finalized once per process: every NeoN-backed
    solver calls it before touching NeoN, so repeated solver runs in one process
    (e.g. the test suite) reuse a single initialization; finalization is
    registered once at interpreter exit.

    The executor the NeoN fields live on comes from :func:`requested_executor`,
    which selects where the data is placed, *not* which Kokkos backends come up:
    ``Kokkos::initialize`` brings up every backend the library was compiled with,
    so a CUDA-enabled build takes a CUDA context per rank even for a Serial run.
    When that context cannot be created, it re-raises with the state that
    explains it; the remedies live in ``doc/reference/cli.rst``.

    Kokkos comes up and, at exit, goes down on the main thread: a caller that
    starts threads (multiRun's regions) calls it first.

    Example::

        mySolver.on_instantiate = ensure_neon_initialized
    """
    global _neon_initialized
    with _NEON_INIT:
        if _neon_initialized:
            return
        try:
            nn.initialize(argv)
        except RuntimeError as error:
            # Kokkos reports a bare CUDA error code from a frame no user can act on;
            # anything else is passed through untouched.
            if "cuda" not in str(error).lower():
                raise
            raise RuntimeError(_gpu_init_report(error)) from error
        _neon_initialized = True
        atexit.register(_finalize_neon)


def _host(vector: Any) -> Any:
    """A NeoN vector as a numpy array on the host."""
    return np.asarray(vector.copy_to_host())


def _copy_field(field: Any) -> Any:
    """A copy of a NeoN field's cell and boundary values, on the field's executor."""
    copy = type(field)(field.exec(), field.name, field.mesh())
    copy.assign(field)
    return copy


# assign copies the executor's vectors, so the copy never leaves the device. As the
# OpenFOAM handlers: no old times, and of the boundary only the values (as OpenFOAM's ==);
# a patch's refValue, valueFraction and refGrad keep what the last pass set
for _kind in (nn.ScalarVolumeField, nn.VectorVolumeField, nn.ScalarSurfaceField):
    register_state_handler(_kind, _copy_field, _kind.assign)


def _save_turbulence(turbulence: NeoNHandle) -> dict[str, Any]:
    """A copy of each of the model's state fields."""
    return {name: _copy_field(turbulence.field(name)) for name in turbulence.state_fields()}


def _restore_turbulence(turbulence: NeoNHandle, saved: dict[str, Any]) -> None:
    """Write the saved fields back into the fields the model holds now."""
    # by name: the model binds a new nuEff each correct
    for name, copy in saved.items():
        turbulence.field(name).assign(copy)


# a turbulence model is declared as one object; its old times are rotated once per step
register_state_handler(NeoNHandle, _save_turbulence, _restore_turbulence)


class NeoNGeometry:
    """The :class:`~neofoam.framework.coupling.MeshGeometry` of a NeoN run, from its mesh.

    A patch's faces are its slice of NeoN's boundary faces, flat in patch order.

    Example::

        ctx.models["coupling"] = Participant(coupling, NeoNGeometry(rt), NeoNFields(rt, ctx.fields))
    """

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def faces(self, patch: str) -> slice:
        """The slice of NeoN's boundary faces that are ``patch``'s."""
        index = int(self.runtime.mesh.boundary().findPatchID(patch))
        offset = self.runtime.nf_mesh.boundary_mesh().offset()
        return slice(offset[index], offset[index + 1])

    def face_centres(self, patch: str) -> Any:
        """The centres of ``patch``'s faces, in mesh order."""
        return _host(self.runtime.nf_mesh.boundary_mesh().face_centers())[self.faces(patch)]

    def face_areas(self, patch: str) -> Any:
        """The areas of ``patch``'s faces, in mesh order."""
        return _host(self.runtime.nf_mesh.boundary_mesh().face_areas())[self.faces(patch)]

    def cell_centres(self) -> Any:
        """The centres of the cells."""
        return _host(self.runtime.nf_mesh.cell_centers)

    def cell_volumes(self) -> Any:
        """The volumes of the cells."""
        return _host(self.runtime.nf_mesh.cell_volumes)


class NeoNFields:
    """The :class:`~neofoam.framework.coupling.FieldAccess` of a NeoN run's volume fields.

    A patch reads its boundary values and is written as fixed values; the cells
    read and write the internal values. A patch it writes is ``calculated`` in
    ``0/<field>``, as :func:`check_written_patches` checks: a boundary correction
    re-applies any other condition.

    Example::

        NeoNFields(rt, ctx.fields).write("T", Patch("interface"), wall_T)
    """

    def __init__(self, runtime: Any, fields: Mapping[str, Any]) -> None:
        self.geometry = NeoNGeometry(runtime)
        self.fields = fields

    def read(self, field: str, location: Any) -> Any:
        """``field``'s values on ``location``: a patch's faces or the cells."""
        if isinstance(location, Patch):
            values = self.fields[field].boundary_data_value()
            return _host(values)[self.geometry.faces(location.name)]
        return _host(self.fields[field].internal_vector())

    def write(self, field: str, location: Any, values: Any) -> None:
        """Set ``field``'s values on ``location``: a patch's fixed values or the cells."""
        values = np.ascontiguousarray(values, dtype=float)
        if isinstance(location, Patch):
            index = int(self.geometry.runtime.mesh.boundary().findPatchID(location.name))
            self.fields[field].set_patch_fixed_values(index, values)
        else:
            nfb.copy_from_host(self.fields[field], values)


class NeoNPatch:
    """A patch of the NeoN field ``field``: its faces, the cells next to them, their values.

    The base of the NeoN solvers' coupled patches. ``set_wall_T`` fixes the face values;
    ``_set_mixed`` makes the patch mixed and keeps the reference and fraction in
    ``mixed``, so a subclass can impose them again after a solve. Example::

        NeoNPatch("T", "interface", ctx).cell_T()
    """

    def __init__(self, field: str, patch: str, ctx: Context) -> None:
        rt = ctx.models["neon_runtime"]
        self.field = field
        self.patch = patch
        self.ctx = ctx
        self.patch_id = int(rt.mesh.boundary().findPatchID(patch))
        boundary = rt.nf_mesh.boundary_mesh()
        offset = boundary.offset()
        self.faces = slice(offset[self.patch_id], offset[self.patch_id + 1])
        self.owners = _host(boundary.face_owners())[self.faces]
        self.areas = _host(boundary.face_areas())[self.faces]
        self.delta_coeffs = _host(boundary.delta_coeffs())[self.faces]
        self.mixed: Optional[tuple[Any, Any]] = None

    def cell_T(self) -> Any:
        """The field in the cells next to the faces, face by face."""
        return _host(self.ctx.fields[self.field].internal_vector())[self.owners]

    def wall_T(self) -> Any:
        """The field on the faces."""
        return _host(self.ctx.fields[self.field].boundary_data_value())[self.faces]

    def set_wall_T(self, values: Any) -> None:
        """Fix the field on the faces to ``values``."""
        self.ctx.fields[self.field].set_patch_fixed_values(
            self.patch_id, np.ascontiguousarray(values, dtype=float)
        )

    def _set_mixed(self, reference: Any, fraction: Any) -> None:
        """Impose the mixed condition, with face values from the current cells."""
        self.mixed = (np.ascontiguousarray(reference), np.ascontiguousarray(fraction))
        nfb.set_patch_mixed_values(self.ctx.fields[self.field], self.patch_id, *self.mixed)


def check_written_patches(ports: Iterable[FieldPort], time_dir: Path) -> None:
    """Raise ``ValueError`` unless every patch a field port writes is ``calculated``.

    Call it at start-up, before the ports are bound to :class:`NeoNFields`: NeoN
    reapplies a patch's own condition when it corrects the boundary, which would
    silently overwrite the written values. ``time_dir`` holds the field files the
    NeoN fields were read from, the start time of the region's case.

    Example::

        check_written_patches(coupling.field_ports, Path("0"))
    """
    for port in ports:
        if not port.receives or port.patch is None:
            continue
        path = time_dir / port.field
        leaves = read_section(path, "boundaryField")[port.patch]
        patch_type = getattr(leaves.get("type"), "text", None)
        if patch_type != "calculated":
            raise ValueError(
                f"{path}: field port '{port.name}' writes patch '{port.patch}' of the NeoN field "
                f"{port.field}, whose type is {patch_type}; NeoN reapplies a patch's own "
                "condition, so a written patch must be calculated"
            )
