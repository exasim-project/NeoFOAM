# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-rank dump of the pressure-reference helpers under ``-parallel``.

Launched once per MPI rank as ``mpirun -np N python
_parallel_pressure_reference_worker.py <case-dir>`` from a decomposed case;
each rank writes ``<case-dir>/parallel_pressure_reference_<rank>.json``. The
serial sibling ``_pressure_reference_worker.py`` does exactly the same thing on
one rank — this one keeps the pipeline identical (``create_init`` ->
``runner.argv`` -> ``runner.run()``, then one ``update_absolute_pressure``) and
only adds ``-parallel`` and the rank identity, so the two dumps can be compared
field by field.

The raw ``pRefCell`` is dumped *next to* ``setRefCellInfo``'s needReference
bool: OpenFOAM's ``setRefCell`` hands a non-negative index only to the rank that
owns the reference cell, so the two disagreeing is the whole point of the
reduction the test is there to check.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf

from neofoam.algorithms.pressure_reference import PressureReferenceConfig
from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pressure_reference import (
    update_absolute_pressure,
)


def _internal(field: Any) -> Any:
    """Internal field values as plain Python lists."""
    return np.asarray(field.internalField()).tolist()


def _need_reference(p: Any, p_rgh: Any) -> bool:
    """The needReference bool of pybFoam's setRefCellInfo, as the init step calls it."""
    pimple_dict = PressureReferenceConfig.load(subdict=("PIMPLE",)).as_foam_dict()
    return pyf.setRefCellInfo(p, p_rgh, pimple_dict, False)[2]


def run(case_dir: Path) -> dict[str, Any]:
    runner = create_init(case_dir=case_dir)
    runner.argv = ["incompressibleVoF", "-parallel"]
    ctx = runner.run()

    p = ctx.fields["p"]
    p_rgh = ctx.fields["p_rgh"]
    rho = ctx.fields["rho"]
    gh = ctx.fields["gh"]
    reference = ctx.models["pressure_reference"]

    result: dict[str, Any] = {
        "rank": pyf.Pstream.myProcNo(),
        "nProcs": pyf.Pstream.nProcs(),
        "parRun": pyf.Pstream.parRun(),
        # Cell centres, so the test can put the per-rank slices back in global
        # order without assuming how decomposePar numbered them.
        "cell_centres_x": np.asarray(ctx.mesh.C().internalField())[:, 0].tolist(),
        "pressure_reference": asdict(reference),
        # setRefCellInfo's bool, called afresh, so the test pins the binding and
        # not the flag the init step cached.
        "need_reference": _need_reference(p, p_rgh),
        "ref_cell_value_of_p_rgh": pyf.getRefCellValue(p_rgh, reference.cell),
        "ref_cell_value_without_reference_cell": pyf.getRefCellValue(p_rgh, -1),
        "rho": _internal(rho),
        "gh": _internal(gh),
        "p_before": _internal(p),
    }

    update_absolute_pressure(
        p,
        p_rgh,
        rho,
        gh,
        ref_cell=reference.cell,
        ref_value=reference.value,
        needs_reference=reference.needs_ref,
    )

    result["p_after"] = _internal(p)
    result["p_rgh_after"] = _internal(p_rgh)
    result["ref_cell_value_of_p_after"] = pyf.getRefCellValue(p, reference.cell)
    return result


def main() -> None:
    case_dir = Path(sys.argv[1]).resolve()
    os.chdir(case_dir)
    result = run(case_dir)
    (case_dir / f"parallel_pressure_reference_{result['rank']}.json").write_text(
        json.dumps(result, indent=1)
    )


if __name__ == "__main__":
    main()
