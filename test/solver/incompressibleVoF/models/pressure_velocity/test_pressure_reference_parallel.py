# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The closed-domain pressure reference across MPI ranks.

``pressure_reference.py`` is written for parallel operation — ``need_reference``
OR-reduces the ``pRefCell >= 0`` sentinel, ``get_ref_cell_value`` picks the
owning rank's value with a max-reduction over a one-element/empty field — but
until this module nothing ever ran it on more than one rank, and neither
reduction does anything observable in serial. ``test_pressure_reference.py``
pins the serial behaviour; this is the same claim set on two ranks.

**Why it matters.** ``Foam::setRefCell`` (findRefCell.C, v2406) assigns a
non-negative cell index on *exactly one* rank — with ``pRefPoint``, the rank
whose subdomain contains the point; every other rank gets ``refCelli = -1``,
the same value it uses to mean "no reference needed". Read naively, every rank
but the owner concludes the domain is open, skips the ``pEqn.H`` level shift,
and the run silently develops a per-rank pressure level. The OR-reduction is
what stops that, and the reduction inside ``get_ref_cell_value`` is what lets a
non-owning rank apply the *same* shift.

**The case.** The closed 4-cell row of the conftest's ``CLOSED_BOX`` with the
reference given as a *point* rather than a cell index
(:data:`PARALLEL_SAFE_REFERENCE`), and with ``VOF_FOUR_CELL_CHANNEL``'s
``system/decomposeParDict`` putting
the reference cell on rank 1 — the non-master, the harder half of both
reductions. The physical set-up is
otherwise unchanged, so the hand-derived expectations of the serial module carry
over verbatim (see its docstring for the derivation):

    alpha.water = (0, 0.25, 0.75, 1),  rho = (1, 250.75, 750.25, 1000)
    gh = -4.905 everywhere,  p_rgh (from 0/p_rgh) = (100, 200, 300, 400)
    p = p_rgh + rho*gh      = (95.095, -1029.92875, -3379.97625, -4505)
    pRefValue - p[2] = 50 + 3379.97625 shifts p and re-levels p_rgh to
    p     = (3525.07125, 2400.0475, 50, -1075.02375)
    p_rgh = (3529.97625, 3629.97625, 3729.97625, 3829.97625)

Init applies that shift itself (createFields.H), so the sampler's ``*_before``
values already carry it and the further corrector-tail call it makes is idempotent.

Both ranks sample the fields in one MPI run. The test restores global order by
cell-centre x.

Tolerance: as in the serial module, ``rtol = 1e-13`` (~50 ulp at the O(5e3)
magnitude of the ``rho*gh`` products), for the derived fields, for the reference
cell landing on ``pRefValue``, and for the reduced reference value being the one
number of the owning rank on every rank.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run, tool
from numpy.testing import assert_allclose

from neofoam.algorithms.pressure_reference import PressureReference
from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pressure_reference import (
    get_ref_cell_value,
    need_reference,
    update_absolute_pressure,
)
from neofoam.tooling.casebuild import block_mesh, patch

from ...conftest import CLOSED_BOX, VOF_FOUR_CELL_CHANNEL
from ...parallel_helpers import NPROCS

# Hand-derived from the case files (see module docstring); identical to the
# serial module's, because the case is the same one with a parallel-safe
# spelling of the same reference cell.
_RHO = [1.0, 250.75, 750.25, 1000.0]
_GH = [-4.905] * 4
_P_LEVELLED = [3525.07125, 2400.0475, 50.0, -1075.02375]
_P_RGH_RELEVELLED = [3529.97625, 3629.97625, 3729.97625, 3829.97625]
# p_rgh in the reference cell as the callable samples it — after init's own
# start-up levelling, so the re-levelled value and not the ``0/p_rgh`` 300.
_P_RGH_AT_REFERENCE_CELL = 3729.97625

_RTOL = 1e-13

# The decomposition the case ships: rank 0 owns global cells 0-1, rank 1 owns
# 2-3, so the reference point (centre of global cell 2) is rank 1's local cell 0.
_EXPECTED_REF_CELLS = [-1, 0]

#: ``pRefPoint``, not ``pRefCell``: ``setRefCell`` reads ``pRefCell`` as a
#: *local* index on the master only, which with two subdomains of two cells each
#: cannot even name the cell the serial module uses (index 2 of 4). The point
#: form is the parallel-safe one — OpenFOAM searches for it and exactly one rank
#: finds it. (0.625 0.5 0.5) is the centre of global cell 2 of the 4-cell row, so
#: this case pins the same reference cell and value as its serial sibling and the
#: hand-derived expectations carry over unchanged.
PARALLEL_SAFE_REFERENCE = patch(
    "system/fvSolution",
    {"PIMPLE.pRefPoint": "(0.625 0.5 0.5)", "PIMPLE.pRefValue": 50},
    remove=["PIMPLE.pRefCell"],
)


@dataclass(frozen=True)
class PressureSample:
    rank: int
    n_procs: int
    parallel: bool
    cell_centres_x: list[float]
    pressure_reference: PressureReference
    need_reference: bool
    ref_cell_value_of_p_rgh: float
    ref_cell_value_without_reference_cell: float
    rho: list[float]
    gh: list[float]
    p_before: list[float]
    p_after: list[float]
    p_rgh_after: list[float]
    ref_cell_value_of_p_after: float


def _internal(field: pyf.volScalarField) -> list[float]:
    return np.asarray(field.internalField()).tolist()


def sample_pressure_reference() -> PressureSample:
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF", "-parallel"]
    ctx = runner.run()
    p, p_rgh, rho, gh = (ctx.fields[name] for name in ("p", "p_rgh", "rho", "gh"))
    reference = ctx.models["pressure_reference"]

    # Exercise the reductions on the actual local reference index, including -1.
    needs_reference = need_reference(reference.cell)
    ref_p_rgh = get_ref_cell_value(p_rgh, reference.cell)
    no_ref_value = get_ref_cell_value(p_rgh, -1)
    p_before = _internal(p)
    update_absolute_pressure(
        p,
        p_rgh,
        rho,
        gh,
        ref_cell=reference.cell,
        ref_value=reference.value,
        needs_reference=reference.needs_ref,
    )

    return PressureSample(
        rank=pyf.Pstream.myProcNo(),
        n_procs=pyf.Pstream.nProcs(),
        parallel=pyf.Pstream.parRun(),
        cell_centres_x=np.asarray(ctx.mesh.C().internalField())[:, 0].tolist(),
        pressure_reference=reference,
        need_reference=needs_reference,
        ref_cell_value_of_p_rgh=ref_p_rgh,
        ref_cell_value_without_reference_cell=no_ref_value,
        rho=_internal(rho),
        gh=_internal(gh),
        p_before=p_before,
        p_after=_internal(p),
        p_rgh_after=_internal(p_rgh),
        ref_cell_value_of_p_after=get_ref_cell_value(p, reference.cell),
    )


@pytest.fixture(scope="module")
def ranks(tmp_path_factory: pytest.TempPathFactory) -> list[PressureSample]:
    case = (VOF_FOUR_CELL_CHANNEL | CLOSED_BOX | PARALLEL_SAFE_REFERENCE | block_mesh()).build_at(
        tmp_path_factory.mktemp("closedRefPoint") / "case"
    )
    run(case, tool("decomposePar"))
    return run(case, sample_pressure_reference, np=NPROCS, timeout=300)


def _in_global_order(
    ranks: list[PressureSample], field: Callable[[PressureSample], list[float]]
) -> list[float]:
    """Concatenate a per-cell quantity from every rank, ordered by cell-centre x."""
    cells = [(x, value) for rank in ranks for x, value in zip(rank.cell_centres_x, field(rank))]
    return [value for _x, value in sorted(cells)]


# --------------------------------------------------------------------------- #
# The run really was decomposed                                                #
# --------------------------------------------------------------------------- #


def test_every_rank_reports_the_shared_parallel_session(
    ranks: list[PressureSample],
) -> None:
    """Anchors the rest: two ranks of one MPI run, not two serial runs."""
    assert [rank.rank for rank in ranks] == [0, 1]
    assert [rank.n_procs for rank in ranks] == [NPROCS, NPROCS]
    assert all(rank.parallel for rank in ranks)


def test_the_reference_cell_is_owned_by_the_non_master_rank(
    ranks: list[PressureSample],
) -> None:
    """setRefCell finds ``pRefPoint`` on rank 1 only; rank 0 gets the same -1 it
    would get on an open domain. Everything below is about that asymmetry."""
    assert [rank.pressure_reference.cell for rank in ranks] == (_EXPECTED_REF_CELLS)


# --------------------------------------------------------------------------- #
# need_reference: the OR-reduction                                             #
# --------------------------------------------------------------------------- #


def test_need_reference_is_true_on_every_rank_of_a_closed_domain(
    ranks: list[PressureSample],
) -> None:
    """Rank 0 holds ``pRefCell = -1`` and must still answer True — without the
    OR-reduction it would read its own sentinel as "open domain" and skip the
    level shift the other rank applies. The cached flag the init step stores in
    ``ctx.models["pressure_reference"]`` — what the solver actually branches on
    every pressure corrector — has to agree with it, value included."""
    assert [rank.need_reference for rank in ranks] == [True, True]
    assert [rank.pressure_reference.needs_ref for rank in ranks] == [True, True]
    assert [rank.pressure_reference.value for rank in ranks] == [50.0, 50.0]


# --------------------------------------------------------------------------- #
# get_ref_cell_value: the max-reduction over one owner                         #
# --------------------------------------------------------------------------- #


def test_get_ref_cell_value_carries_the_owning_ranks_value_or_zero_to_every_rank(
    ranks: list[PressureSample],
) -> None:
    """Rank 0 does not hold the cell at all, so the number it reports can only
    have come over MPI — and it must be rank 1's, to round-off. Every rank passing
    -1 is OpenFOAM's ``returnReduce(0, sumOp)`` case; the max-over-empty-fields
    composition must answer 0 and not ``-VGREAT``."""
    assert_allclose(
        [rank.ref_cell_value_of_p_rgh for rank in ranks],
        [_P_RGH_AT_REFERENCE_CELL] * NPROCS,
        rtol=_RTOL,
        atol=0,
        err_msg="closedRefPoint on 2 ranks: every rank must report the owning rank's value",
    )
    assert [rank.ref_cell_value_without_reference_cell for rank in ranks] == ([0.0] * NPROCS)


# --------------------------------------------------------------------------- #
# update_absolute_pressure: one pressure level over the whole domain           #
# --------------------------------------------------------------------------- #


def test_the_decomposed_case_builds_the_hand_derived_density_and_gravity_head(
    ranks: list[PressureSample],
) -> None:
    """Anchors every expectation below: decomposing the case did not change the
    fields the level shift is computed from."""
    assert_allclose(
        _in_global_order(ranks, lambda rank: rank.rho),
        _RHO,
        rtol=_RTOL,
        atol=0,
        err_msg="closedRefPoint on 2 ranks",
    )
    assert_allclose(
        _in_global_order(ranks, lambda rank: rank.gh),
        _GH,
        rtol=_RTOL,
        atol=0,
        err_msg="closedRefPoint on 2 ranks",
    )


def test_the_same_level_shift_is_applied_on_every_rank(
    ranks: list[PressureSample],
) -> None:
    """One shift, applied on both ranks — including the one that owns no
    reference cell — giving the serial answer: the level is a property of the
    domain and not of the subdomain. ``p_before`` is what *init* leaves behind
    (createFields.H's shift, already applied), ``p_after`` what a further
    corrector-tail call leaves, and after either the reference cell reads
    ``pRefValue``.
    """
    fields: tuple[tuple[str, Callable[[PressureSample], list[float]]], ...] = (
        ("p_before", lambda rank: rank.p_before),
        ("p_after", lambda rank: rank.p_after),
    )
    for key, field in fields:
        assert_allclose(
            _in_global_order(ranks, field),
            _P_LEVELLED,
            rtol=_RTOL,
            atol=0,
            err_msg=f"closedRefPoint on 2 ranks: {key} must be shifted by pRefValue - p[2]",
        )
    assert_allclose(
        _in_global_order(ranks, lambda rank: rank.p_rgh_after),
        _P_RGH_RELEVELLED,
        rtol=_RTOL,
        atol=0,
        err_msg="closedRefPoint on 2 ranks: p_rgh relevelled from shifted p",
    )
    assert_allclose(
        [rank.ref_cell_value_of_p_after for rank in ranks],
        [50.0] * NPROCS,
        rtol=_RTOL,
        atol=0,
        err_msg="closedRefPoint on 2 ranks: the reference cell must land on pRefValue",
    )
