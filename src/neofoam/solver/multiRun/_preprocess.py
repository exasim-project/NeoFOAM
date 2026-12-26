# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's meshing: the case's ``system/preprocess.yaml``, once, while a region has no mesh."""

import logging
import subprocess
import sys
from pathlib import Path

from neofoam.framework.tools import PreprocessConfig

logger = logging.getLogger(__name__)


def _is_foam_case(region: str, case_dir: Path) -> bool:
    """Whether ``region`` is an OpenFOAM mesh region (``system/<region>/fvSchemes``)."""
    return (case_dir / "system" / region / "fvSchemes").is_file()


def unmeshed(regions: list[str], case_dir: Path = Path(".")) -> list[str]:
    """The OpenFOAM regions of ``regions`` without a mesh, ``constant/<region>/polyMesh``."""
    return [
        region
        for region in regions
        if _is_foam_case(region, case_dir)
        and not (case_dir / "constant" / region / "polyMesh").is_dir()
    ]


def preprocess_case(case_dir: Path) -> None:
    """Run ``neofoam preprocess <case_dir>`` in a process of its own."""
    # not in-process: a Foam::Time built from an argList before the regions' own
    # breaks how NeoN reads their system/<region>/fvSchemes ("excess tokens")
    command = [sys.executable, "-m", "neofoam.cli.app", "preprocess", str(case_dir.resolve())]
    subprocess.run(command, check=True)


def mesh_unmeshed(regions: list[str], case_dir: Path = Path(".")) -> None:
    """Run the case's ``system/preprocess.yaml`` on the case root if a region has no mesh.

    Without the file, or once every region has a mesh, nothing runs: a rerun keeps
    the mesh, and removing it (``Allclean``) meshes the case again. The pipeline runs
    as ``neofoam preprocess`` does (:func:`preprocess_case`). Raises ``ValueError`` if
    it leaves a region without a mesh.
    """
    if not PreprocessConfig.get_default_path(case_dir).is_file():
        return
    missing = unmeshed(regions, case_dir)
    if not missing:
        logger.info("multiRun: every region has a mesh, system/preprocess.yaml is not run")
        return
    logger.info("multiRun: %s have no mesh, running system/preprocess.yaml", ", ".join(missing))
    preprocess_case(case_dir)
    still = unmeshed(regions, case_dir)
    if still:
        raise ValueError(
            f"system/preprocess.yaml wrote no mesh for the regions {still} "
            "(constant/<region>/polyMesh); splitMeshRegions names each region after its cellZone"
        )
