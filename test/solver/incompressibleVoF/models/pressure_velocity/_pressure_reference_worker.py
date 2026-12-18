# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Run the VoF staged init once, then the corrector tail's ``update_absolute_pressure``.

Run in the case as ``python _pressure_reference_worker.py [-parallel]``. Emits its result
through ``_worker.emit``: in the case, or on several ranks in each ``processor<rank>/``.

The pipeline is driven as production does it (``create_init`` -> ``runner.argv`` ->
``runner.run()``). ``*_before`` is the state the *init* leaves behind, which on a closed
domain is already levelled: the ``pressure_reference`` step runs createFields.H's own
``if (p_rgh.needReference())`` block.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
from _worker import emit, internal

from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pressure_reference import (
    update_absolute_pressure,
)


def run(case_dir: Path, options: list[str]) -> dict[str, Any]:
    runner = create_init(case_dir=case_dir)
    runner.argv = ["incompressibleVoF", *options]
    ctx = runner.run()

    p, p_rgh, rho, gh = (ctx.fields[name] for name in ("p", "p_rgh", "rho", "gh"))
    reference = ctx.models["pressure_reference"]

    result: dict[str, Any] = {
        "rank": pyf.Pstream.myProcNo(),
        "nProcs": pyf.Pstream.nProcs(),
        "parRun": pyf.Pstream.parRun(),
        # Cell centres, so the test can put the per-rank slices back in global
        # order without assuming how decomposePar numbered them.
        "cell_centres_x": np.asarray(ctx.mesh.C().internalField())[:, 0].tolist(),
        "pressure_reference": asdict(reference),
        "rho": internal(rho),
        "gh": internal(gh),
        "p_rgh_before": internal(p_rgh),
        "p_before": internal(p),
        "ref_cell_value_of_p_rgh": pyf.getRefCellValue(p_rgh, reference.cell),
        "ref_cell_value_without_reference_cell": pyf.getRefCellValue(p_rgh, -1),
    }
    if not pyf.Pstream.parRun():  # collective: the ranks' cell counts may differ
        result["ref_cell_values_of_p_rgh"] = [
            pyf.getRefCellValue(p_rgh, cell) for cell in range(ctx.mesh.nCells())
        ]

    p.assign(p + 1.0)  # init left p up to date, which would hide an updater that does nothing
    update_absolute_pressure(p, p_rgh, rho, gh, reference)

    result["p_after"] = internal(p)
    result["p_rgh_after"] = internal(p_rgh)
    result["ref_cell_value_of_p_after"] = pyf.getRefCellValue(p, reference.cell)
    return result


def main() -> None:
    result = run(Path.cwd(), sys.argv[1:])
    if pyf.Pstream.parRun():
        os.chdir(f"processor{pyf.Pstream.myProcNo()}")
    emit(result)


if __name__ == "__main__":
    main()
