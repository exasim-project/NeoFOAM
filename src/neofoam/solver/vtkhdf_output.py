# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A region's VTKHDF output beside its time directories (``vtkhdf:`` in controlDict.yaml)."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional, Union

import neon
import numpy as np
import pybFoam as pyf
from neon.vtkhdf import PolyhedronFaces, Precision, UnstructuredMesh, VtkHdfWriter
from pydantic import ConfigDict, Field

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.field_writer.writer import FieldHook
from neofoam.io import YAML, BaseConfig, IOStrategy
from neofoam.io.vtkhdf_case import Block, record_region, write_case_index

__all__ = ["VtkHdfConfig", "VtkHdfWriteHook", "add_vtkhdf_output"]

_FOAM_FIELDS = (pyf.volScalarField, pyf.volVectorField)
_VOLUME_FIELDS = (*_FOAM_FIELDS, neon.ScalarVolumeField, neon.VectorVolumeField)
# a step at the start time, as its time directory names it, is the start step
_SAME_TIME = 1e-12


@IOStrategy(YAML("system/controlDict.yaml", subdict="vtkhdf"))
class VtkHdfConfig(BaseConfig):
    """The ``vtkhdf`` block of ``system/controlDict.yaml``: VTKHDF beside the time directories.

    The solver writes, at the start and on every write time, its cells to
    ``<directory>/internalMesh.vtkhdf`` and each patch to
    ``<directory>/patches/<patch>.vtkhdf``, and ``<directory>/case.vtkhdf`` is one file
    over all of them for ParaView (6.2 for polyhedra). ``fields`` are the fields the
    time directories get unless listed; ``patches`` is all patches but the processor and
    empty ones, a list of names, or ``false``. ``compression`` is the deflate level
    (after shuffle; 0: off), ``precision`` the fields' type (``f64``, ``f32``, ``f16``);
    the mesh stays float64. A run started after time 0 continues the files: their steps
    after its start time are dropped, so the fields must stay the same, and keep the
    type and compression they have. Writing needs ``h5py``. Example::

        vtkhdf:
          fields: [T, U]
          patches: [inlet, outlet]
          precision: f32
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    fields: Optional[list[str]] = None
    patches: Union[bool, list[str]] = True
    directory: Path = Path("VTK")
    compression: int = Field(default=1, ge=0, le=9)
    precision: Precision = "f64"


def _config(case_dir: Path) -> Optional[VtkHdfConfig]:
    """The case's ``vtkhdf`` block; ``None`` without one or with ``enabled: false``."""
    try:
        config = VtkHdfConfig.load(case_dir=case_dir)
    except (FileNotFoundError, KeyError):
        return None
    return config if config.enabled else None


def _comm() -> Any:
    """The mpi4py communicator of a parallel run (its ranks write one file); ``None`` serial."""
    if not (pyf.Pstream.parRun() and pyf.Pstream.nProcs() > 1):
        return None
    from mpi4py import MPI  # noqa: PLC0415 - the optional extra neofoam[mpi], MPI runs only

    return MPI.COMM_WORLD


def _mesh(arrays: Mapping[str, Any]) -> UnstructuredMesh:
    """A mesh of ``vtk_cells``' or ``vtk_patches``' arrays."""
    faces = arrays.get("faces")
    return UnstructuredMesh(
        arrays["points"],
        arrays["connectivity"],
        arrays["offsets"],
        arrays["cell_types"],
        faces=None if faces is None else PolyhedronFaces(**faces),
    )


def _cell_values(field: Any) -> np.ndarray:
    """A volume field's cell values on the host."""
    if isinstance(field, _FOAM_FIELDS):
        return np.asarray(field.internalField())
    return np.asarray(field.internal_vector().copy_to_host())


def _patch_values(field: Any, index: int) -> np.ndarray:
    """A volume field's values on the patch ``index`` of the boundary, on the host."""
    if isinstance(field, _FOAM_FIELDS):
        return np.asarray(nfb.patch_values(field)[index])
    offset = field.mesh().boundary_mesh().offset()
    values = np.asarray(field.boundary_data_value().copy_to_host())
    return values[int(offset[index]) : int(offset[index + 1])]


def _step_time(value: float) -> float:
    """The loop's time without its round-off, so ParaView finds the step at a written time."""
    # 0.025 summed from 25 steps of 0.001 is 0.025000000000000015: ParaView asked for 0.025
    # shows the step before it
    return float(f"{value:.12g}")


class _Dataset(NamedTuple):
    """One file of the region: its block, its writer and its patch (``None``: the cells)."""

    block: Block
    writer: VtkHdfWriter
    patch: Optional[int]


class RegionOutput:
    """The VTKHDF files of one region: its cells and patches, and its part of the case index."""

    def __init__(
        self,
        ctx: Any,
        mesh_region: str,
        config: VtkHdfConfig,
        extra_fields: Mapping[str, Callable[[], Any]],
    ) -> None:
        self._ctx = ctx
        self._directory = config.directory
        self._config = config
        self._region = mesh_region
        self._extra = dict(extra_fields)
        self._names = self._field_names(config.fields)
        self._comm = _comm()
        # a run from time 0 starts the files anew; a later one continues them
        start = _step_time(ctx.time.value)
        self._start = start
        restart = start if start > 0 else None
        prefix = () if mesh_region == "region0" else (mesh_region,)
        self._datasets = [
            self._dataset((*prefix, "internalMesh"), nfb.vtk_cells(ctx.mesh), restart)
        ]
        for patch in self._patches(config.patches):
            path = (*prefix, "patches", patch["name"])
            self._datasets.append(self._dataset(path, patch, restart, patch["index"]))

    def _field_names(self, listed: Optional[list[str]]) -> list[str]:
        """The listed fields, else the written volume fields and the extra ones."""
        available = {**self._ctx.fields, **self._extra}
        if listed is None:
            names = {name for name in self._ctx.write_fields if name in self._ctx.fields}
            return sorted(n for n in names | set(self._extra) if self._is_volume(n))
        unknown = [name for name in listed if name not in available]
        if unknown:
            raise KeyError(f"vtkhdf: no fields {unknown}; available: {sorted(available)}")
        return list(listed)

    def _is_volume(self, name: str) -> bool:
        """Whether ``name`` is a scalar or vector volume field."""
        return isinstance(self._field(name), _VOLUME_FIELDS)

    def _field(self, name: str) -> Any:
        """The field ``name``, an extra one through its getter."""
        getter = self._extra.get(name)
        return self._ctx.fields[name] if getter is None else getter()

    def _patches(self, selected: Union[bool, list[str]]) -> list[dict[str, Any]]:
        """The exported patches ``selected`` names (``True``: all)."""
        if selected is False:
            return []
        patches = list(nfb.vtk_patches(self._ctx.mesh))
        if selected is True:
            return patches
        names = [patch["name"] for patch in patches]
        unknown = [name for name in selected if name not in names]
        if unknown:
            raise ValueError(f"vtkhdf: no patches {unknown}; available: {names}")
        return [patch for patch in patches if patch["name"] in selected]

    def _dataset(
        self,
        assembly: tuple[str, ...],
        arrays: Mapping[str, Any],
        restart: Optional[float],
        patch: Optional[int] = None,
    ) -> _Dataset:
        """The writer of one file, at ``assembly`` (relative to the output directory)."""
        block = Block(assembly, Path(*assembly).with_suffix(".vtkhdf"))
        path = self._directory / block.file
        return _Dataset(
            block,
            VtkHdfWriter(
                path,
                _mesh(arrays),
                self._comm,
                restart_time=restart,
                compression=self._config.compression,
                precision=self._config.precision,
            ),
            patch,
        )

    def write_start(self) -> None:
        """Write the start as a step, unless a continued file has it already."""
        times = self._datasets[0].writer.times
        if times and abs(times[-1] - self._start) <= _SAME_TIME * max(1.0, abs(self._start)):
            self._update_index()
            return
        self.write()

    def write(self) -> None:
        """Write the current time's fields into every file, then the region's part of the index."""
        time = _step_time(self._ctx.time.value)
        fields = {name: self._field(name) for name in self._names}
        for dataset in self._datasets:
            if dataset.patch is None:
                data = {name: _cell_values(field) for name, field in fields.items()}
            else:
                data = {name: _patch_values(field, dataset.patch) for name, field in fields.items()}
            dataset.writer.write(time, cell_data=data)
        self._update_index()

    def _update_index(self) -> None:
        """Record the region's files and rewrite the case index (the region's root)."""
        if self._comm is not None and self._comm.rank != 0:
            return
        record_region(self._directory, self._region, [d.block for d in self._datasets])
        write_case_index(self._directory, [self._region])


@FieldHook.register
class VtkHdfWriteHook(FieldHook):
    """Write through ``inner``, then the region's VTKHDF files; see :func:`add_vtkhdf_output`."""

    field_hook_type: Literal["vtkhdf"] = "vtkhdf"
    inner: Any
    output: Any

    def write_fields(self, fields: Mapping[str, Any]) -> None:
        self.inner.write_fields(fields)
        self.output.write()


def add_vtkhdf_output(
    ctx: Any,
    mesh_region: str = "region0",
    extra_fields: Optional[Mapping[str, Callable[[], Any]]] = None,
) -> None:
    """Write the region's VTKHDF files beside its time directories, as :class:`VtkHdfConfig` says.

    Use it in a solver's init, after its writer's hook is in place (it wraps it, so
    the files follow every write of the time directories) and the start is known; it
    writes the start step right away. Nothing happens without a ``vtkhdf`` block in
    ``system/controlDict.yaml``. ``extra_fields`` are fields not in ``ctx.fields``, by
    a getter (a turbulence model's ``nut``); they are written by default too.
    ``mesh_region`` other than ``region0`` puts the files into ``<directory>/<region>/``. A
    moving mesh raises ``ValueError``: the files hold one static mesh. Example::

        add_vtkhdf_output(ctx, extra_fields={"nut": ctx.models["turbulence"].nut})
    """
    config = _config(Path("."))
    if config is None:
        return
    if ctx.mesh.dynamic():
        raise ValueError(
            f"vtkhdf: the mesh of {mesh_region} moves; VTKHDF output needs a static one"
        )
    output = RegionOutput(ctx, mesh_region, config, extra_fields or {})
    writer = ctx.models["writer"]
    writer.hook = VtkHdfWriteHook(inner=writer.hook, output=output)
    output.write_start()
