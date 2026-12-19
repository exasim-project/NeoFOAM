# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The closed-domain pressure reference on two MPI ranks.

``Foam::setRefCell`` gives a non-negative cell index only to the rank that owns the reference
cell. Every other rank gets -1, the value that also means "no reference needed". All ranks
must still see the same ``needs_ref`` flag and apply the same shift, or each rank would
develop its own pressure level.

**Case.** The closed case of ``test_pressure_reference.py``, whose docstring derives the
expected values and the tolerance. The reference is given as a point, and the template's
``system/decomposeParDict`` puts its cell on rank 1, so the master is the rank without it.

Both ranks run ``_pressure_reference_worker.py`` in one ``mpirun`` and emit their own result;
cells are put back in global order by cell-centre x, not by decomposePar's numbering.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from _worker import RESULT
from numpy.testing import assert_allclose

from neofoam.tooling.casebuild import block_mesh, patch

from ...conftest import CLOSED_BOX, VOF_FOUR_CELL_CHANNEL
from ...parallel_helpers import NPROCS, decompose, run_mpi

_WORKER = Path(__file__).parent / "_pressure_reference_worker.py"

_RHO = [1.0, 250.75, 750.25, 1000.0]
_GH = [-4.905] * 4
_P_LEVELLED = [3525.07125, 2400.0475, 50.0, -1075.02375]
_P_RGH_RELEVELLED = [3529.97625, 3629.97625, 3729.97625, 3829.97625]

_RTOL = 1e-13

#: ``setRefCell`` reads ``pRefCell`` as a local index on the master, which cannot name a cell
#: of rank 1. The point is the centre of global cell 2, the serial module's reference cell.
PARALLEL_SAFE_REFERENCE = patch(
    "system/fvSolution",
    {"PIMPLE.pRefPoint": "(0.625 0.5 0.5)", "PIMPLE.pRefValue": 50},
    remove=["PIMPLE.pRefCell"],
)


@pytest.fixture(scope="module")
def ranks(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    """Mesh and decompose the case, run the worker on two ranks, return both dumps."""
    case = (
        (VOF_FOUR_CELL_CHANNEL | CLOSED_BOX | PARALLEL_SAFE_REFERENCE | block_mesh())
        .build_at(tmp_path_factory.mktemp("closedRefPoint") / "case")
        .path
    )
    decompose(case)
    run_mpi([sys.executable, str(_WORKER), "-parallel"], case)
    return [json.loads((case / f"processor{rank}" / RESULT).read_text()) for rank in range(NPROCS)]


def _in_global_order(ranks: list[dict[str, Any]], key: str) -> list[float]:
    """Concatenate a per-cell quantity from every rank, ordered by cell-centre x."""
    cells = [(x, value) for rank in ranks for x, value in zip(rank["cell_centres_x"], rank[key])]
    return [value for _x, value in sorted(cells)]


def test_every_rank_reports_the_shared_parallel_session(ranks: list[dict[str, Any]]) -> None:
    """Two ranks of one MPI run, not two serial runs."""
    assert [rank["rank"] for rank in ranks] == [0, 1]
    assert [rank["nProcs"] for rank in ranks] == [NPROCS, NPROCS]
    assert all(rank["parRun"] for rank in ranks)


def test_every_rank_gets_the_reference_but_only_one_owns_its_cell(
    ranks: list[dict[str, Any]],
) -> None:
    assert [rank["pressure_reference"] for rank in ranks] == [
        {"cell": -1, "value": 50.0, "needs_ref": True},
        {"cell": 0, "value": 50.0, "needs_ref": True},
    ]


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        # Sampled after init, so the re-levelled value and not the 300 of 0/p_rgh.
        ("ref_cell_value_of_p_rgh", 3729.97625),
        ("ref_cell_value_of_p_after", 50.0),
    ],
)
def test_every_rank_reads_the_owning_ranks_reference_cell_value(
    ranks: list[dict[str, Any]], key: str, expected: float
) -> None:
    assert_allclose(
        [rank[key] for rank in ranks], [expected] * NPROCS, rtol=_RTOL, atol=0, err_msg=key
    )


def test_the_reference_cell_value_is_zero_when_no_rank_owns_the_cell(
    ranks: list[dict[str, Any]],
) -> None:
    assert [rank["ref_cell_value_without_reference_cell"] for rank in ranks] == [0.0] * NPROCS


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("rho", _RHO),
        ("gh", _GH),
        ("p_before", _P_LEVELLED),
        ("p_after", _P_LEVELLED),
        ("p_rgh_after", _P_RGH_RELEVELLED),
    ],
)
def test_the_decomposed_fields_reach_the_serial_values(
    ranks: list[dict[str, Any]], key: str, expected: list[float]
) -> None:
    assert_allclose(
        _in_global_order(ranks, key), expected, rtol=_RTOL, atol=0, err_msg=f"2 ranks: {key}"
    )
