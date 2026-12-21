# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The closed-domain pressure reference of the VoF PIMPLE algorithm.

incompressibleVoF always *solves* for ``p_rgh`` (interFoam's dynamic pressure);
the absolute pressure ``p`` is only ever reconstructed as ``p_rgh + rho*gh``.
On a **closed** domain that reconstruction leaves the pressure level
undetermined, so interFoam's ``pEqn.H`` pins it::

    p == p_rgh + rho*gh;
    if (p_rgh.needReference())
    {
        p += dimensionedScalar("p", p.dimensions(),
                               pRefValue - getRefCellValue(p, pRefCell));
        p_rgh = p - rho*gh;
    }

``pressure_reference.py`` is the Python composition of that block plus the two
OpenFOAM primitives pybFoam does not bind: ``getRefCellValue``, and the
``needReference()`` answer, which ``setRefCell`` computes but whose ``bool``
return the binding drops — it survives as the sign of the cell index. This
module pins all three.

``createFields.H`` runs the *same* block once at start-up, immediately after
``setRefCell``, so a case whose pressure corrector never runs (``frozenFlow
yes``) still writes a correctly levelled ``p_rgh``. The ``pressure_reference``
init step is where NeoFOAM does it, so the levelling is pinned here twice: on
the fields as init leaves them (``*_before``) and after a further corrector-tail
call (``*_after``).

Two real 4-cell cases, identical apart from their ``0/p_rgh`` boundary
conditions, make the open/closed distinction observable:

* ``CLOSED_BOX`` — one ``wall`` patch, ``fixedFluxPressure`` (fixes a
  *gradient*): closed, and built with :data:`CLOSED_REFERENCE`
  (``pRefCell 2; pRefValue 50``). Neither is the default 0, so honouring the
  cell index and the value are separate claims.
* ``OPEN_DOMAIN`` — the interFoam damBreak ``atmosphere`` arrangement, a
  ``totalPressure`` patch (a ``fixedValue`` descendant): open, and built with
  :data:`NO_REFERENCE`, which strips ``pRefCell``/``pRefValue`` from the PIMPLE
  dict entirely.

Both are variants of the package conftest's ``VOF_FOUR_CELL_CHANNEL`` template — the unit
box cut into 4 cells along x (cell centres at y = 0.5) with the interFoam
damBreak properties, so every expected value is hand-derivable:

    alpha.water = (0, 0.25, 0.75, 1),  rho = alpha*1000 + (1 - alpha)*1
                                           = (1, 250.75, 750.25, 1000)
    g = (0, -9.81, 0), hRef = 0  ->  gh = g & C = -4.905 in every cell
    p_rgh (from 0/p_rgh)                   = (100, 200, 300, 400)
    p = p_rgh + rho*gh = (95.095, -1029.92875, -3379.97625, -4505)

and for the closed case, with ``pRefValue - p[2] = 50 + 3379.97625``:

    p     = (3525.07125, 2400.0475, 50, -1075.02375)
    p_rgh = p - rho*gh = (3529.97625, 3629.97625, 3729.97625, 3829.97625)

Each case is initialized and sampled in its own subprocess once per session.

Tolerance: the expected values above are exact decimals, but the runtime path
computes them through products of order 5e3 (``rho*gh``), so a handful of ulp
of round-off is expected — ``rtol=1e-13`` is ~50 ulp at that magnitude and
still four orders tighter than any physically meaningful difference. The same
``rtol`` covers the values that must stay unchanged (the open-domain block
touches nothing) and the reference cell landing on ``pRefValue``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run
from numpy.testing import assert_allclose

from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSchemes,
    PimpleFvSolution,
)
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pressure_reference import (
    get_ref_cell_value,
    need_reference,
    update_absolute_pressure,
)
from neofoam.tooling.casebuild import patch

from ...conftest import CLOSED_BOX, OPEN_DOMAIN, VOF_FOUR_CELL_CHANNEL

# Hand-derived from the case files (see module docstring).
_RHO = [1.0, 250.75, 750.25, 1000.0]
_GH = [-4.905, -4.905, -4.905, -4.905]
_P_RGH_FILE = [100.0, 200.0, 300.0, 400.0]
_P_RECONSTRUCTED = [95.095, -1029.92875, -3379.97625, -4505.0]
_P_LEVELLED = [3525.07125, 2400.0475, 50.0, -1075.02375]
_P_RGH_RELEVELLED = [3529.97625, 3629.97625, 3729.97625, 3829.97625]

_RTOL = 1e-13

#: The closed case's reference, deliberately neither the default 0 cell nor the
#: default 0 value, so honouring the cell index and the value are separate
#: claims. The open case drops both keys: its ``totalPressure`` inlet already
#: pins the level, exactly as the interFoam damBreak tutorial does.
CLOSED_REFERENCE = patch("system/fvSolution", {"PIMPLE.pRefCell": 2, "PIMPLE.pRefValue": 50})
NO_REFERENCE = patch("system/fvSolution", remove=["PIMPLE.pRefCell", "PIMPLE.pRefValue"])


class ReferenceSettings(TypedDict):
    cell: int
    value: float
    needs_ref: bool


class PressureSample(TypedDict):
    pressure_reference: ReferenceSettings
    need_reference: bool
    rho: list[float]
    gh: list[float]
    p_rgh_before: list[float]
    p_before: list[float]
    ref_cell_values_of_p_rgh: list[float]
    ref_cell_value_without_reference_cell: float
    p_after: list[float]
    p_rgh_after: list[float]
    ref_cell_value_of_p_after: float


def _internal(field: pyf.volScalarField) -> list[float]:
    return np.asarray(field.internalField()).tolist()


def sample_pressure_reference() -> PressureSample:
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    ctx = runner.run()

    p = ctx.fields["p"]
    p_rgh = ctx.fields["p_rgh"]
    rho = ctx.fields["rho"]
    gh = ctx.fields["gh"]
    reference = ctx.models["pressure_reference"]

    needs_reference = need_reference(reference.cell)
    rho_values, gh_values = _internal(rho), _internal(gh)
    p_rgh_before, p_before = _internal(p_rgh), _internal(p)
    ref_values = [get_ref_cell_value(p_rgh, cell) for cell in range(ctx.mesh.nCells())]
    no_reference_value = get_ref_cell_value(p_rgh, -1)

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
        pressure_reference=ReferenceSettings(
            cell=reference.cell, value=reference.value, needs_ref=reference.needs_ref
        ),
        need_reference=needs_reference,
        rho=rho_values,
        gh=gh_values,
        p_rgh_before=p_rgh_before,
        p_before=p_before,
        ref_cell_values_of_p_rgh=ref_values,
        ref_cell_value_without_reference_cell=no_reference_value,
        p_after=_internal(p),
        p_rgh_after=_internal(p_rgh),
        ref_cell_value_of_p_after=get_ref_cell_value(p, reference.cell),
    )


def _sample_case(case_name: str, tmp_path_factory: pytest.TempPathFactory) -> PressureSample:
    variant = CLOSED_BOX | CLOSED_REFERENCE if case_name == "closed" else OPEN_DOMAIN | NO_REFERENCE
    case = (VOF_FOUR_CELL_CHANNEL | variant).build_at(tmp_path_factory.mktemp(case_name) / "case")
    return run(case, sample_pressure_reference)


@pytest.fixture(scope="session")
def closed(tmp_path_factory: pytest.TempPathFactory) -> PressureSample:
    return _sample_case("closed", tmp_path_factory)


@pytest.fixture(scope="session")
def open_domain(tmp_path_factory: pytest.TempPathFactory) -> PressureSample:
    return _sample_case("open", tmp_path_factory)


# --------------------------------------------------------------------------- #
# need_reference / the pressure_reference init step                            #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "case_fixture, expected_need_reference, expected_reference",
    [
        # Every p_rgh patch is fixedFluxPressure, so no patch fixes the level
        # and setRefCell hands back the case's cell index and value.
        pytest.param("closed", True, {"cell": 2, "value": 50.0, "needs_ref": True}, id="closed"),
        # The totalPressure patch fixes the level, exactly as damBreak's
        # ``atmosphere`` does — setRefCell takes the no-reference path, leaving
        # the cell at -1 and the value at 0, so the case need not carry
        # pRefCell/pRefValue at all.
        pytest.param(
            "open_domain",
            False,
            {"cell": -1, "value": 0.0, "needs_ref": False},
            id="open",
        ),
    ],
)
def test_the_pressure_reference_follows_the_p_rgh_boundary_conditions(
    request: pytest.FixtureRequest,
    case_fixture: str,
    expected_need_reference: bool,
    expected_reference: dict[str, Any],
) -> None:
    run = request.getfixturevalue(case_fixture)
    assert run["need_reference"] is expected_need_reference
    assert run["pressure_reference"] == expected_reference


# --------------------------------------------------------------------------- #
# get_ref_cell_value                                                           #
# --------------------------------------------------------------------------- #


def test_get_ref_cell_value_reads_the_cell_and_is_zero_when_none_is_owned(
    open_domain: PressureSample, closed: PressureSample
) -> None:
    """``0/p_rgh`` is the non-uniform list (100 200 300 400). Sampled on the open
    case because the closed one's start-up levelling moves p_rgh off the file
    values before anything can read them. Where no rank owns the cell,
    OpenFOAM's ``returnReduce(refCelli >= 0 ? field[refCelli] : 0, sumOp)`` is 0.
    """
    assert_allclose(
        open_domain["ref_cell_values_of_p_rgh"], _P_RGH_FILE, rtol=_RTOL, atol=0, err_msg="open"
    )
    assert closed["ref_cell_value_without_reference_cell"] == 0.0


# --------------------------------------------------------------------------- #
# createFields.H: the same levelling, applied once at start-up                  #
# --------------------------------------------------------------------------- #


def test_startup_levels_p_and_relevels_p_rgh_on_a_closed_domain(closed: PressureSample) -> None:
    """Init already leaves both fields shifted — createFields.H does not wait for
    the pressure corrector, and a frozen-flow case never gets one. Without the
    start-up re-levelling p_rgh keeps whatever level ``0/p_rgh`` carried."""
    assert_allclose(
        closed["p_before"],
        _P_LEVELLED,
        rtol=_RTOL,
        atol=0,
        err_msg="closed: init must apply createFields.H's level shift to p",
    )
    assert_allclose(
        closed["p_rgh_before"],
        _P_RGH_RELEVELLED,
        rtol=_RTOL,
        atol=0,
        err_msg="closed: init must relevel p_rgh from the shifted p",
    )


def test_startup_leaves_an_open_domain_unlevelled(open_domain: PressureSample) -> None:
    """The shift is guarded by needReference(), so an open domain keeps the file
    values — its level is already fixed by the totalPressure patch."""
    assert_allclose(
        open_domain["p_rgh_before"],
        _P_RGH_FILE,
        rtol=_RTOL,
        atol=0,
        err_msg="open: init must leave p_rgh as 0/p_rgh holds it",
    )


# --------------------------------------------------------------------------- #
# update_absolute_pressure: the pEqn.H tail                                    #
# --------------------------------------------------------------------------- #


def test_the_case_builds_the_hand_derived_density_and_gravity_head(
    closed: PressureSample,
) -> None:
    """Anchors every other expectation in this module: rho and gh are what the
    hand derivation in the docstring assumes."""
    assert_allclose(closed["rho"], _RHO, rtol=_RTOL, atol=0, err_msg="closed")
    assert_allclose(closed["gh"], _GH, rtol=_RTOL, atol=0, err_msg="closed")


def test_the_reference_correction_only_reconstructs_p_on_an_open_domain(
    open_domain: PressureSample,
) -> None:
    """No level shift: p stays the ``p_rgh + rho*gh`` reconstruction the init step
    already built, and p_rgh is unchanged from what ``0/p_rgh`` holds."""
    assert_allclose(
        open_domain["p_after"],
        _P_RECONSTRUCTED,
        rtol=_RTOL,
        atol=0,
        err_msg="open: p must be p_rgh + rho*gh",
    )
    assert_allclose(
        open_domain["p_after"],
        open_domain["p_before"],
        rtol=_RTOL,
        atol=0,
        err_msg="open: p must stay as init left it",
    )
    assert_allclose(
        open_domain["p_rgh_after"],
        _P_RGH_FILE,
        rtol=_RTOL,
        atol=0,
        err_msg="open: p_rgh must stay as 0/p_rgh holds it",
    )


def test_the_level_shift_pins_the_reference_cell_and_relevels_p_rgh(
    closed: PressureSample,
) -> None:
    """The shift is built from the reference cell's own value, so the cell lands
    on pRefValue; ``p_rgh = p - rho*gh`` after it, so the two stay consistent."""
    assert_allclose(
        closed["ref_cell_value_of_p_after"],
        50.0,
        rtol=_RTOL,
        atol=0,
        err_msg="closed: the reference cell must land on pRefValue",
    )
    assert_allclose(
        closed["p_after"],
        _P_LEVELLED,
        rtol=_RTOL,
        atol=0,
        err_msg="closed: p shifted by pRefValue - p[pRefCell]",
    )
    assert_allclose(
        closed["p_rgh_after"],
        _P_RGH_RELEVELLED,
        rtol=_RTOL,
        atol=0,
        err_msg="closed: p_rgh relevelled from the shifted p",
    )


# --------------------------------------------------------------------------- #
# p_rgh, not p, is the solved variable                                         #
# --------------------------------------------------------------------------- #


def test_pimple_assembles_and_solves_the_pressure_equation_on_p_rgh() -> None:
    """``fvMatrix::solve`` looks the field name up in ``solvers``; declaring
    p_rgh (and no p) is what makes p_rgh the solved variable. ``pcorr`` is the
    start-up flux projection's own field, not a pressure alias. The equation is
    assembled on it too — ``fvm::laplacian(rAUf, p_rgh)``, never on p."""
    assert sorted(PimpleFvSolution.required_solvers()) == [
        "U",
        "UFinal",
        "p_rgh",
        "p_rghFinal",
        "pcorr",
        "pcorrFinal",
    ]
    laplacians = PimpleFvSchemes.model_fields["laplacianSchemes"].annotation
    assert sorted(f.alias for f in laplacians.model_fields.values()) == [
        "default",
        "laplacian(nuEff,U)",
        "laplacian(rAUf,p_rgh)",
    ]
