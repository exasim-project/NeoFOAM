# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A mesh study of fake commands: hex and tet "meshes", solves taking them, a summary.

The solve template holds a file ``mesh`` that the taken mesh folder replaces.
"""

import csv
from pathlib import Path
from typing import Annotated

from neofoam.tooling.casebuild import Pipeline, from_template, param, patch, run, take
from neofoam.tooling.study import Out, Runs, Study


def mesher(template: str, size: str) -> Pipeline:
    """A fake mesher: a file named by the size, the template's shape as mesh, its kind."""
    return (
        from_template(template)
        | run("touch", param(size))
        | run("cp", "-r", "shape", "mesh", outputs=["mesh/"])
        | run("cp", "shape/kind", "kind", outputs=["kind"])
    )


hexes = mesher("mesh/hex", "n").over("hex.csv")
tets = mesher("mesh/tet", "h").over("tet.csv")
solve = (
    from_template("case")
    | take("mesh", by="mesh")
    | take("kind", by="mesh")
    | patch("system/settings", {"endTime": param("end")})
    | run("cp", "{study_dir}/solve.csv", "table.csv")
    # quoting: triple quotes, a backslash and an empty arg reach printf as written
    | run("printf", '"""%s|%s\\n', "", "x", log="printed")
    | run("touch", "solved", outputs=["solved"])
).over("solve.csv")


def summary(runs: Annotated[Runs, "solved"], table: Annotated[Path, Out("summary.csv")]) -> None:
    """Write every run's id, workflow and table columns to summary.csv."""
    with table.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["id", "workflow", "mesh", "end"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)


study = Study((hexes & tets) >> solve >> summary, base_dir=Path(__file__).parent)
