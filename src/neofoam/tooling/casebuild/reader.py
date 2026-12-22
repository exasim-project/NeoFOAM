# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Read a materialized case's fields back into numpy, in the calling process.

Kept off the :class:`~neofoam.tooling.casebuild.pipeline.CaseDir` value (which is a
pure case-*construction* handle) so ``pipeline.py`` stays free of numpy and pybFoam:
reading a field is a distinct concern from building a case.

The requested time folder is staged as ``0/`` in a temporary case, so a freshly
constructed ``Time`` (which starts at ``startTime``) reads it: ``Time.setTime`` needs a
``pyf.instant``, which has no Python constructor. Each time folder therefore gets a
``Time`` and ``fvMesh`` of its own; constructing them takes a few milliseconds.

Only the ``internalField`` entry is read: constructing the whole field would
construct every boundary condition with it, and a condition needing more than its own
file (``fanPressure``, coupled types) aborts a read that only wants cell values.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Union

import numpy as np
import pybFoam as pyf
from pybFoam import (
    surfaceScalarField,
    surfaceVectorField,
    volScalarField,
    volVectorField,
)

from neofoam.tooling.casebuild.pipeline import CaseDir


def _resolve_time_dir(case: Path, time: Union[float, str]) -> Path:
    """Return the time directory to read: the latest numeric dir, a named one, or a time's."""
    if isinstance(time, (int, float)):
        # OpenFOAM's default timeFormat general and timePrecision 6 name the folder.
        return case / f"{time:.6g}"
    if time != "latest":
        return case / time
    numeric = [d for d in case.iterdir() if d.is_dir() and d.name.replace(".", "", 1).isdigit()]
    if not numeric:
        raise FileNotFoundError(f"No numeric time directory in {case}")
    return max(numeric, key=lambda d: float(d.name))


@contextmanager
def _case_environment(case: Path) -> Iterator[None]:
    """Export what ``argList`` would, so ``<case>``/``<system>`` includes resolve, then restore."""
    # A directly-constructed Time skips argList, which is what sets these.
    previous = {key: os.environ.get(key) for key in ("FOAM_CASE", "FOAM_CASENAME")}
    os.environ["FOAM_CASE"] = str(case)
    os.environ["FOAM_CASENAME"] = case.name
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


#: The pybFoam class that reads a field's internal values, by the ``class`` in its header.
_READERS: dict[str, Any] = {
    "volScalarField": volScalarField,
    "volVectorField": volVectorField,
    "surfaceScalarField": surfaceScalarField,
    "surfaceVectorField": surfaceVectorField,
}


class Fields:
    """The internal fields of one time folder, read by name: ``fields["p"]``.

    Yielded by :func:`open_fields` and valid only inside its ``with`` block. Each
    read returns a copy, so the array outlives the mesh it was read on.
    """

    def __init__(self, mesh: Any, staged_time: Path, time_dir: Path) -> None:
        self._mesh = mesh
        self._staged_time = staged_time
        self._time_dir = time_dir

    def __getitem__(self, name: str) -> np.ndarray[Any, Any]:
        if self._mesh is None:
            raise RuntimeError(f"read {name!r} after its open_fields block of {self._time_dir}")
        path = self._staged_time / name
        if not path.is_file():
            raise FileNotFoundError(f"{self._time_dir} has no field {name!r}")
        # Decode leniently: a binary-format field has an ASCII header but a
        # non-UTF-8 internalField payload, which read_text() would choke on.
        header = path.read_bytes().decode("utf-8", "replace")
        reader = next((cls for key, cls in _READERS.items() if key in header), None)
        if reader is None:
            raise ValueError(f"Unsupported field type for {name} in {self._time_dir}")
        return np.array(reader.read_internal_field(self._mesh, name), copy=True)


@contextmanager
def open_fields(case: CaseDir, *, time: Union[float, str] = "latest") -> Iterator[Fields]:
    """Open the fields of *case* at *time* (``"latest"``, a time folder name, or a time).

    Use it to read several fields of one time folder on one ``Time`` and mesh; for a
    single field :meth:`CaseDir.read_field` is shorter. ``FOAM_CASE`` and
    ``FOAM_CASENAME`` point at a staged copy of the case inside the block and are
    restored afterwards. Scalar fields read as ``(N,)``, vector fields as ``(N, 3)``::

        with open_fields(case, time="0.5") as fields:
            U, p = fields["U"], fields["p"]
    """
    time_dir = _resolve_time_dir(case.path, time)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "case"
        shutil.copytree(case.path / "system", staged / "system")
        shutil.copytree(case.path / "constant", staged / "constant")
        shutil.copytree(time_dir, staged / "0")
        # A case that starts later would read its own start time, which is not staged.
        # The last entry of a dictionary wins, so this also covers a startTime it includes.
        with (staged / "system" / "controlDict").open("a") as control_dict:
            control_dict.write("\nstartFrom startTime;\nstartTime 0;\n")
        with _case_environment(staged):
            runtime = pyf.Time(str(staged.parent), staged.name)
            fields = Fields(pyf.fvMesh(runtime), staged / "0", time_dir)
            try:
                yield fields
            finally:
                # Free the mesh before its Time, and before the staged case is removed,
                # even when the caller keeps `fields` past the block.
                fields._mesh = None
                del runtime


def read_field(
    case: CaseDir, name: str, *, time: Union[float, str] = "latest"
) -> np.ndarray[Any, Any]:
    """Read field *name*'s internal field from *case* (``time`` as in :func:`open_fields`).

    A one-field :func:`open_fields`. Returns the internal field as a numpy array
    (``(N,)`` scalar, ``(N, 3)`` vector).
    """
    with open_fields(case, time=time) as fields:
        return fields[name]
