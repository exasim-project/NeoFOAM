# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Write U_x on the vertical centreline (x = 0.5) at the last written time to centreline.csv.

Run in a meshed, solved case directory. Each row of cells is interpolated linearly
in x to x = 0.5, giving one (y, U_x) point per row of cells.
"""

import csv
from pathlib import Path

import numpy as np
import pybFoam as pyf

from neofoam.tooling.casebuild import CaseDir

CENTRE_X = 0.5


def main() -> None:
    case = CaseDir(Path.cwd())
    velocity = case.read_field("U")  # latest time, read in its own process
    # Time and mesh stay bound: the centres array views memory the mesh owns.
    runtime = pyf.Time(str(case.path.parent), case.path.name)
    mesh = pyf.fvMesh(runtime)
    centres = np.asarray(mesh.C().internalField())
    with (case.path / "centreline.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["y", "Ux"])
        for y in np.unique(np.round(centres[:, 1], 12)):
            row = np.isclose(centres[:, 1], y)
            order = np.argsort(centres[row, 0])
            ux = np.interp(CENTRE_X, centres[row, 0][order], velocity[row, 0][order])
            writer.writerow([f"{y:.12g}", f"{ux:.12g}"])


if __name__ == "__main__":
    main()
