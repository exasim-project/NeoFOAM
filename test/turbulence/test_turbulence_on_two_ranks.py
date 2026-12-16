# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A turbulence closure on two ranks gives the serial fields, cell by cell.

The volume fields store the ghost cells behind the owned cells, so every closure loop,
scratch field and reduction has to stop at the owned cells. A closure that sized one by its
internal vector solves on the wrong rows, mixes the ghost values into a sum or throws on
the size checks of the operators; on one rank the vectors have no ghost cells and nothing
shows. Both closures are checked: ``native`` is the C++ one ``create_turbulence_model``
selects (neoPimpleFoam), ``python`` the NeoN ModelSpec one ``incompressibleFluidNeoN`` runs.

The case is the turbulence parity box (8x8x8, no walls, seeded random fields) split in two
along x by ``cases/split_x/decomposeParDict``; ``_parallel_worker.py`` takes one correct step
serially and under ``mpirun -np 2``, and the cells are matched by their centres. The k,
epsilon and omega solves run to 1e-14, so the tolerance is that of the solves relative to
the field peak: the Krylov iterations differ on two ranks.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
import pytest
from _helpers import FPE_TRAP_OFF, run_python

from neofoam.tooling.casebuild import Pipeline, copy, run
from turbulence._parity_case import parity_case

_HERE = Path(__file__).parent
_WORKER = _HERE / "_parallel_worker.py"
_NPROCS = 2

#: The solves' tolerance relative to the field peak, with margin for the iteration counts.
_TOLERANCE = 1e-9


def _case(model: str) -> Pipeline:
    """The parity box carrying *model*, ready to decompose."""
    return parity_case(model) | copy(
        _HERE / "cases" / "split_x" / "decomposeParDict", "system/decomposeParDict"
    )


@functools.cache
def _gpu_available() -> bool:
    """Whether the neon GPU executor can be constructed on this host."""
    probe = "import neon._neon as nn; nn.initialize(['probe']); nn.GPUExecutor(); nn.finalize()"
    return run_python(probe, Path.cwd(), check=False, env=FPE_TRAP_OFF).returncode == 0


def _by_centre(dumps: list[Path]) -> dict[str, np.ndarray]:
    """The fields of all dumps, sorted by cell centre."""
    loaded = [np.load(dump) for dump in dumps]
    centres = np.concatenate([dump["C"] for dump in loaded])
    order = np.lexsort(np.round(centres, 12).T)
    names = [name for name in loaded[0].files if name != "C"]
    return {name: np.concatenate([dump[name] for dump in loaded])[order] for name in names}


@pytest.mark.parametrize(
    "backend",
    [
        "native",
        pytest.param(
            "python",
            marks=pytest.mark.xfail(
                strict=True,
                reason="field arithmetic results (nut + nu) have no exchanged ghost cells, "
                "so their interpolation refuses on two ranks",
            ),
        ),
    ],
)
@pytest.mark.parametrize("model", ["kOmegaSST", "kEpsilon"])
@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_turbulence_on_two_ranks_equals_serial(
    executor: str, model: str, backend: str, tmp_path: Path
) -> None:
    if executor == "GPU" and not _gpu_available():
        pytest.skip("no GPU executor available on this host")
    worker = [sys.executable, str(_WORKER), executor, backend]
    serial = (_case(model) | run(*worker)).build_at(tmp_path / "serial")
    parallel = (
        _case(model) | run("decomposePar") | run(*worker, "-parallel", np=_NPROCS)
    ).build_at(tmp_path / "parallel")

    expected = _by_centre([serial.path / "fields_0.npz"])
    actual = _by_centre([parallel.path / f"fields_{rank}.npz" for rank in range(_NPROCS)])

    assert sorted(actual) == sorted(expected)
    assert "nut" in expected
    for name, values in expected.items():
        np.testing.assert_allclose(
            actual[name],
            values,
            rtol=0,
            atol=_TOLERANCE * np.abs(values).max(),
            err_msg=f"{name} of {model} ({backend}), 8x8x8 box on two ranks, {executor}",
        )
