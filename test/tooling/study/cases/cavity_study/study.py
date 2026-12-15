# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The cavity on n x n cells for every row of cavity.csv, the centreline profiles plotted."""

import csv
from pathlib import Path
from typing import Annotated

from matplotlib.figure import Figure

from neofoam.tooling.casebuild import configs, from_template, param, patch, run
from neofoam.tooling.study import Out, Runs, Study
from neofoam.tools.block_mesh import BlockMeshDictConfig

CELLS = {BlockMeshDictConfig: {"blocks": [{"cells": [param("n"), param("n"), 1]}]}}

cavity = (
    from_template("template")
    | configs(CELLS)
    | patch("system/controlDict", {"endTime": param("end")})
    | run("blockMesh", outputs=["constant/polyMesh/"])
    | run("neofoam", "solver", "incompressiblefluidneon")
    | run("python", "{study_dir}/centreline.py", outputs=["centreline.csv"])
).over("cavity.csv")


def compare(
    runs: Annotated[Runs, "centreline.csv"], plot: Annotated[Path, Out("compare.png")]
) -> None:
    """Plot U_x over y on the centreline of every run, labelled by its id."""
    figure = Figure()
    axes = figure.subplots()
    for each in runs:
        with Path(each["path"], "centreline.csv").open(newline="") as file:
            profile = list(csv.DictReader(file))
        y, ux = ([float(point[key]) for point in profile] for key in ("y", "Ux"))
        axes.plot(ux, y, marker="o", label=each["id"])
    axes.set_xlabel("U_x on x = 0.5")
    axes.set_ylabel("y")
    axes.legend()
    figure.savefig(plot, dpi=120)


study = Study(cavity >> compare, base_dir=Path(__file__).parent)
