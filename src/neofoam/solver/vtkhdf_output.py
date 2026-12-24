# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A region's VTKHDF output beside its time directories (``vtkhdf:`` in controlDict.yaml)."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Optional, Union

import numpy as np
import pybFoam as pyf
from pydantic import ConfigDict, Field, ValidationError

from neofoam import neofoam_bindings as nfb
from neofoam.algorithms.field_writer.writer import FieldHook
from neofoam.io import YAML, BaseConfig, IOStrategy
from neofoam.solver.regions import ControlDictConfig, region_comm

if TYPE_CHECKING:
    from neon.vtkhdf import VtkHdfWriter
    from neon.vtkhdf.case import Block

__all__ = ["VtkHdfConfig", "VtkHdfWriteHook", "add_vtkhdf_output", "warn_unindexed_regions"]

_FOAM_FIELDS = (pyf.volScalarField, pyf.volVectorField)
# a step at the start time, as its time directory names it, is the start step
_SAME_TIME = 1e-12
# Every HDF5 call of the process: NeoN's writer and h5py may share one libhdf5 (a conda
# environment's), which is not thread-safe, and multiRun runs its regions on threads.
_HDF5 = threading.RLock()


@IOStrategy(YAML("system/controlDict.yaml", subdict="vtkhdf"))
class VtkHdfConfig(BaseConfig):
    """The ``vtkhdf`` block of ``system/controlDict.yaml``: VTKHDF beside the time directories.

    Every region writes, at the start and on every write time, its cells to
    ``<directory>/<region>/internalMesh.vtkhdf`` and each patch to
    ``<directory>/<region>/patches/<patch>.vtkhdf`` (a single-region case without the
    ``<region>/``), and ``<directory>/case.vtkhdf`` is one file over all of them for
    ParaView (6.2 for polyhedra). ``fields`` are the fields the time directories
    get unless listed; ``patches`` is all patches but the processor and empty ones,
    a list of names, or ``false``. ``compression`` is the deflate level (after
    shuffle; 0: off), ``precision`` the fields' type (``f64``, ``f32``); the
    mesh stays float64. A run started after time 0 continues the files: their steps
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
    # neon.vtkhdf.Precision; spelled out, so the block reads without importing NeoN
    precision: Literal["f32", "f64"] = "f64"


def _config(case_dir: Path) -> Optional[VtkHdfConfig]:
    """The case's ``vtkhdf`` block; ``None`` without one or with ``enabled: false``."""
    try:
        config = VtkHdfConfig.load(case_dir=case_dir)
    except (FileNotFoundError, KeyError):
        return None
    return config if config.enabled else None


def _case_regions(mesh_region: str, case_dir: Path) -> list[str]:
    """The regions whose files the case index joins: the multiRun's, else this one."""
    try:
        participants = list(ControlDictConfig.load(case_dir=case_dir).participants)
    except (FileNotFoundError, ValidationError):
        return [mesh_region]
    return participants if mesh_region in participants else [mesh_region]


def _recorded(directory: Path, regions: list[str]) -> list[str]:
    """The ``regions`` that recorded their files for the case index: those that write VTKHDF."""
    from neon.vtkhdf.case import RECORDS  # noqa: PLC0415 - NeoN's writer only with a vtkhdf block

    return [region for region in regions if (directory / RECORDS / f"{region}.json").exists()]


def warn_unindexed_regions(regions: list[str], case_dir: Path) -> None:
    """Warn once about the ``regions`` the case index leaves out, as they wrote no VTKHDF.

    Use it once every region has run (multiRun does): before, a region may just not have
    written yet. Nothing happens without a ``vtkhdf`` block. Example::

        warn_unindexed_regions(["fluid", "controller"], Path("."))
    """
    config = _config(case_dir)
    if config is None:
        return
    unindexed = sorted(set(regions) - set(_recorded(case_dir / config.directory, regions)))
    if unindexed:
        warnings.warn(
            f"vtkhdf: the regions {unindexed} wrote no VTKHDF files; "
            f"{config.directory / 'case.vtkhdf'} leaves them out",
            stacklevel=2,
        )


def _cell_values(field: Any) -> np.ndarray:
    """A volume field's cell values on the host."""
    if isinstance(field, _FOAM_FIELDS):
        return np.asarray(field.internalField())
    return np.asarray(field.internal_vector().copy_to_host())


def _boundary_values(
    field: Any, patches: list[tuple[int, str]]
) -> dict[tuple[int, str], np.ndarray]:
    """A volume field's values on ``patches`` (index in the boundary, name), on the host."""
    if isinstance(field, _FOAM_FIELDS):
        return {patch: np.asarray(field[patch[1]]) for patch in patches}
    offset = [int(start) for start in field.mesh().boundary_mesh().offset()]
    values = np.asarray(field.boundary_data_value().copy_to_host())
    return {(i, name): values[offset[i] : offset[i + 1]] for i, name in patches}


def _is_volume(field: Any) -> bool:
    """Whether ``field`` is a scalar or vector volume field, of OpenFOAM or of NeoN."""
    import neon  # noqa: PLC0415 - NeoN's writer only with a vtkhdf block

    return isinstance(field, (*_FOAM_FIELDS, neon.ScalarVolumeField, neon.VectorVolumeField))


def _step_time(value: float) -> float:
    """The loop's time without its round-off, so ParaView finds the step at a written time."""
    # 0.025 summed from 25 steps of 0.001 is 0.025000000000000015: ParaView asked for 0.025
    # shows the step before it
    return float(f"{value:.12g}")


def _same_time(first: float, second: float) -> bool:
    """Whether two step times are one, as a time directory names it."""
    return abs(first - second) <= _SAME_TIME * max(1.0, abs(second))


def _same_steps(first: list[float], second: list[float]) -> bool:
    """Whether two files' steps are at the same times."""
    return len(first) == len(second) and all(map(_same_time, first, second))


def _steps_before(times: list[float], start: float) -> list[float]:
    """A continued file's step times before ``start`` (its step at ``start`` left out)."""
    return times[:-1] if times and _same_time(times[-1], start) else times


def _block(assembly: tuple[str, ...]) -> Block:
    """The case index's block at ``assembly``, its file relative to the output directory."""
    from neon.vtkhdf.case import Block  # noqa: PLC0415 - NeoN's writer only with a vtkhdf block

    # a suffix appended, not swapped: a patch named wall.a keeps its name
    return Block(assembly, Path(*assembly[:-1], f"{assembly[-1]}.vtkhdf"))


class _Dataset(NamedTuple):
    """One file of the region: its block, its writer, its patch (index, name; ``None``: cells)."""

    block: Block
    writer: VtkHdfWriter
    patch: Optional[tuple[int, str]]


class RegionOutput:
    """The VTKHDF files of one region: its cells and patches, and its part of the case index."""

    def __init__(
        self,
        ctx: Any,
        mesh_region: str,
        config: VtkHdfConfig,
        extra_fields: Mapping[str, Callable[[], Any]],
        case_dir: Path,
    ) -> None:
        self._ctx = ctx
        self._directory = case_dir / config.directory
        self._config = config
        self._region = mesh_region
        self._regions = _case_regions(mesh_region, case_dir)
        self._extra = dict(extra_fields)
        self._names = self._field_names(config.fields)
        self._comm = region_comm()
        # a run from time 0 starts the files anew; a later one continues them
        self._start = _step_time(ctx.time.value)
        restart = self._start if self._start > 0 else None
        prefix = () if mesh_region == "region0" else (mesh_region,)
        self._datasets = [
            self._dataset((*prefix, "internalMesh"), nfb.vtk_cells(ctx.mesh), restart)
        ]
        for patch in self._patches(config.patches):
            path = (*prefix, "patches", patch["name"])
            self._datasets.append(
                self._dataset(path, patch, restart, (patch["index"], patch["name"]))
            )

    def _field_names(self, listed: Optional[list[str]]) -> list[str]:
        """The listed fields, else the written volume fields and the extra ones."""
        available = {**self._ctx.fields, **self._extra}
        if listed is None:
            names = {name for name in self._ctx.write_fields if name in self._ctx.fields}
            return sorted(n for n in names | set(self._extra) if _is_volume(self._field(n)))
        unknown = [name for name in listed if name not in available]
        if unknown:
            raise KeyError(f"vtkhdf: no fields {unknown}; available: {sorted(available)}")
        return list(listed)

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
        patch: Optional[tuple[int, str]] = None,
    ) -> _Dataset:
        """The writer of one file, at ``assembly`` (relative to the output directory)."""
        from neon.vtkhdf import PolyhedronFaces, UnstructuredMesh, VtkHdfWriter  # noqa: PLC0415

        block = _block(assembly)
        faces = arrays.get("faces")
        mesh = UnstructuredMesh(
            arrays["points"],
            arrays["connectivity"],
            arrays["offsets"],
            arrays["cell_types"],
            faces=None if faces is None else PolyhedronFaces(**faces),
        )
        with _HDF5:
            writer = VtkHdfWriter(
                self._directory / block.file,
                mesh,
                self._comm,
                restart_time=restart,
                compression=self._config.compression,
                precision=self._config.precision,
            )
        return _Dataset(block, writer, patch)

    def write_start(self) -> None:
        """Write the start as a step into each file that lacks it (a continued file may have it).

        The files must hold the same steps before the start, else ``ValueError``: one
        new or written in part since (a patch added on a restart) would leave the case
        index, which keeps the steps every file has, without steps.
        """
        with _HDF5:
            written = [d.writer.times for d in self._datasets]
        before = [_steps_before(times, self._start) for times in written]
        if not all(_same_steps(times, before[0]) for times in before):
            steps = {str(d.block.file): times for d, times in zip(self._datasets, before)}
            raise ValueError(
                f"vtkhdf: the files in {self._directory} hold different steps before the "
                f"start {self._start}: {steps}; remove {self._directory} or start from "
                "time 0 to write them anew"
            )
        self._write([d for d, w, b in zip(self._datasets, written, before) if w == b])

    def write(self) -> None:
        """Write the current time's fields into every file, then the region's part of the index."""
        self._write(self._datasets)

    def _write(self, datasets: list[_Dataset]) -> None:
        """Write the current time's fields into ``datasets``' files, then update the index."""
        time = _step_time(self._ctx.time.value)
        fields = {name: self._field(name) for name in self._names}
        # each field's boundary once per write, not once per patch: a copy from the device
        patches = [dataset.patch for dataset in datasets if dataset.patch is not None]
        boundary = (
            {name: _boundary_values(f, patches) for name, f in fields.items()} if patches else {}
        )
        cells = {name: _cell_values(field) for name, field in fields.items()}
        with _HDF5:
            for dataset in datasets:
                if dataset.patch is None:
                    data = cells
                else:
                    data = {name: values[dataset.patch] for name, values in boundary.items()}
                dataset.writer.write(time, cell_data=data)
            self._update_index()

    def _update_index(self) -> None:
        """Record the region's files and rewrite the case index (the region's root)."""
        from neon.vtkhdf.case import record_region, write_case_index  # noqa: PLC0415

        if self._comm is not None and self._comm.rank != 0:
            return
        record_region(self._directory, self._region, [d.block for d in self._datasets])
        # a region without VTKHDF output (a Python solver) never records: the index leaves
        # it out rather than wait for it
        write_case_index(self._directory, _recorded(self._directory, self._regions))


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
    *,
    case_dir: Path,
) -> None:
    """Write the region's VTKHDF files beside its time directories, as :class:`VtkHdfConfig` says.

    Use it in a solver's init, after its writer's hook is in place (it wraps it, so
    the files follow every write of the time directories) and the start is known; it
    writes the start step right away. Nothing happens without a ``vtkhdf`` block in
    ``system/controlDict.yaml``. ``extra_fields`` are fields not in ``ctx.fields``, by
    a getter (a turbulence model's ``nut``); they are written by default too.
    ``mesh_region`` other than ``region0`` puts the files into ``<directory>/<region>/``.
    ``case_dir`` is the case the solver's init read (``StagedInitRunner.case_dir``): the
    block and a relative ``directory`` are found there. A moving mesh raises
    ``ValueError``: the files hold one static mesh. Example::

        add_vtkhdf_output(ctx, extra_fields={"nut": nut}, case_dir=init.case_dir)
    """
    config = _config(case_dir)
    if config is None:
        return
    if ctx.mesh.dynamic():
        raise ValueError(
            f"vtkhdf: the mesh of {mesh_region} moves; VTKHDF output needs a static one"
        )
    output = RegionOutput(ctx, mesh_region, config, extra_fields or {}, case_dir)
    writer = ctx.models["writer"]
    writer.hook = VtkHdfWriteHook(inner=writer.hook, output=output)
    output.write_start()
