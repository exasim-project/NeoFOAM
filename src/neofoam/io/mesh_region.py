# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Where the files of an OpenFOAM mesh region lie in its case."""

from pathlib import Path
from typing import Union

__all__ = ["mesh_region_kwargs", "region_file", "region_path"]

# The files of the case as a whole, never of one of its mesh regions.
_CASE_FILES = frozenset({"controlDict", "controlDict.yaml", "coupling.yaml"})
_REGION_DIRECTORIES = frozenset({"constant", "system"})


def region_path(directory: Path, mesh_region: str) -> Path:
    """``directory`` of a case (``constant``, ``system`` or a time) as ``mesh_region`` has it.

    OpenFOAM keeps a named mesh region's files one level down, in
    ``<directory>/<mesh_region>``; the default region, ``region0``, keeps them in
    ``directory`` itself. Use :func:`region_file` for a case-relative file path,
    which also keeps the case's own files (``system/controlDict``) where they are.

    Example::

        time_dir = region_path(case_dir / "0", "solid")   # case_dir/0/solid
    """
    if mesh_region in ("", ".", "..") or Path(mesh_region).name != mesh_region:
        raise ValueError(f"mesh region {mesh_region!r} is not a directory name")
    return directory if mesh_region == "region0" else directory / mesh_region


def mesh_region_kwargs(mesh_region: str) -> dict[str, str]:
    """The ``mesh_region`` keyword of a model's ``@load``/``@detect`` call: none for ``region0``.

    Passed only for a named region, so a plugin's function written without the
    keyword keeps working on the default region.

    Example::

        spec._detect_func(case_dir, **mesh_region_kwargs(mesh_region))
    """
    return {} if mesh_region == "region0" else {"mesh_region": mesh_region}


def region_file(file: Union[str, Path], mesh_region: str) -> Path:
    """The case-relative ``file`` (``constant/<name>``, ``system/<name>``) of ``mesh_region``.

    A file directly in ``constant`` or ``system`` moves to ``<directory>/<mesh_region>/``;
    ``system/controlDict``, ``system/controlDict.yaml`` and ``system/coupling.yaml``
    belong to the case and stay, as does any other path.

    Example::

        region_file("constant/thermalProperties", "solid")   # constant/solid/thermalProperties
    """
    path = Path(file)
    if path.name in _CASE_FILES or str(path.parent) not in _REGION_DIRECTORIES:
        return path
    return region_path(path.parent, mesh_region) / path.name
