# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A turbulence closure on two ranks gives the serial fields, cell by cell.

Both NeoN closures take one ``correct`` step on the parity box: ``native`` is the C++ one
(neoPimpleFoam), ``python`` the ModelSpec one (incompressibleFluidNeoN).

That box has no walls. The cells the omega and epsilon wall functions overwrite are checked on
the walled cube, whose cut separates neighbouring wall cells, and through a gradient: the
equations pin those cells, so a solved field hardly shows a neighbour rank's old value.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from _helpers import by_centre
from _parity import require_executor
from _templates.meshes import simple_decomposition

from neofoam.tooling.casebuild import Pipeline, run
from turbulence._parity_case import PARITY_WORKER, parity_case, wall_function_case

#: Of the field peak: the solves run to 1e-14, in other Krylov iterations on two ranks.
_TOLERANCE = 1e-9

_FIELDS = {
    ("kOmegaSST", "native"): ["nut"],
    ("kEpsilon", "native"): ["nut"],
    ("kOmegaSST", "python"): ["nut", "k", "omega"],
    ("kEpsilon", "python"): ["nut", "k", "epsilon"],
}


def _assert_two_ranks_equal_serial(
    case: Pipeline, role: list[str], fields: list[str], tolerance: float, path: Path
) -> None:
    """Run the worker's *role* on one and two ranks; *tolerance* is a fraction of the peak."""
    worker = [sys.executable, str(PARITY_WORKER), *role]
    built = (
        case
        | run(*worker)
        | simple_decomposition(2, {"n": "(2 1 1)"})
        | run("decomposePar")
        | run(*worker, "-parallel", np=2)
    ).build_at(path)

    def serial_and_ranks(name: str) -> tuple[np.ndarray, np.ndarray]:
        ranks = [np.load(built.path / f"subject_{name}_{rank}.npy") for rank in range(2)]
        return np.load(built.path / f"subject_{name}.npy"), np.concatenate(ranks)

    orders = [by_centre(centres) for centres in serial_and_ranks("C")]
    for name in fields:
        serial, ranks = (v[order] for v, order in zip(serial_and_ranks(name), orders))
        np.testing.assert_allclose(
            ranks,
            serial,
            rtol=0,
            atol=tolerance * np.abs(serial).max(),
            err_msg=f"{name}, {' '.join(role)}",
        )


@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
@pytest.mark.parametrize("model, backend", _FIELDS)
def test_turbulence_on_two_ranks_equals_serial(
    model: str, backend: str, executor: str, tmp_path: Path
) -> None:
    require_executor(executor)

    _assert_two_ranks_equal_serial(
        parity_case(model),
        ["subject", executor, backend],
        _FIELDS[model, backend],
        _TOLERANCE,
        tmp_path / "case",
    )


@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_refreshed_wall_cells_reach_the_neighbour_rank(executor: str, tmp_path: Path) -> None:
    """Seeded ``k``, ``omega`` and ``epsilon``; no solve, so equal to round-off."""
    require_executor(executor)

    _assert_two_ranks_equal_serial(
        wall_function_case("kOmegaSST"),
        ["refreshed_wall_cells", executor],
        ["grad_omega", "grad_epsilon"],
        1e-12,
        tmp_path / "case",
    )
