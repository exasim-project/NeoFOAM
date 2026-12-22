# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case layout helpers for the parallel VoF comparisons."""

from __future__ import annotations

import shutil
from pathlib import Path

_HERE = Path(__file__).parent

# Two subdomains, split along y — see the file's own comment for why that split
# and not an x-split. Cases that ship their own system/decomposeParDict (the
# pressure-reference row) do not use it.
DECOMPOSE_PAR_DICT = _HERE / "_parallel_decomposeParDict"
NPROCS = 2


def install_decompose_par_dict(case: Path) -> None:
    """Give ``case`` the shared two-subdomain decomposeParDict."""
    shutil.copyfile(DECOMPOSE_PAR_DICT, case / "system" / "decomposeParDict")


def rank_case(case: Path, rank: int, dest: Path) -> Path:
    """Copy one rank's sub-case out as a standalone case at ``dest``.

    ``processor<rank>/`` carries its own ``constant/polyMesh`` and time
    directories but no ``system/`` — decomposePar leaves the dictionaries in the
    parent — so the two halves are recombined here. Lets the per-rank fields be
    read with the same OpenFOAM reader every other comparison uses, instead of
    parsing the written files by hand.
    """
    shutil.copytree(case / f"processor{rank}", dest)
    shutil.copytree(case / "system", dest / "system")
    return dest
