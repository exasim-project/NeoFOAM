# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The closed-domain pressure reference of the VoF PIMPLE algorithm.

incompressibleVoF solves for ``p_rgh`` and only reconstructs ``p = p_rgh + rho*gh``. On a
closed domain the pressure level is then undetermined, so interFoam's ``pEqn.H`` pins it::

    p == p_rgh + rho*gh;
    if (p_rgh.needReference())
    {
        p += dimensionedScalar("p", p.dimensions(),
                               pRefValue - getRefCellValue(p, pRefCell));
        p_rgh = p - rho*gh;
    }

``createFields.H`` runs the same block once at start-up, so a case whose pressure corrector
never runs (``frozenFlow yes``) still writes a levelled ``p_rgh``. Both passes are checked:
``*_before`` is what init leaves behind, ``*_after`` what a further corrector-tail call makes of
a ``p`` that was moved off its value.

**Cases.** Two variants of the conftest's ``VOF_FOUR_CELL_CHANNEL`` (the unit box in 4 cells
along x), which differ in their ``0/p_rgh`` boundary conditions: ``closed`` has only
``fixedFluxPressure`` patches, ``open`` has a ``totalPressure`` patch that fixes the level, as
damBreak's ``atmosphere`` does. ``_pressure_reference_worker.py`` runs each in its own process.

**Expected values**, derived by hand from the case files:

    alpha.water = (0, 0.25, 0.75, 1)  ->  rho = alpha*1000 + (1 - alpha)*1
    g = (0, -9.81, 0), hRef = 0, cell centres at y = 0.5  ->  gh = -4.905
    open:    p = p_rgh + rho*gh, with p_rgh as 0/p_rgh holds it
    closed:  p is shifted by pRefValue - p[2] = 50 + 3379.97625, then p_rgh = p - rho*gh

**Tolerance.** The values are exact decimals, but the run computes them through products of
order 5e3 (``rho*gh``): ``rtol = 1e-13`` is about 50 ulp at that magnitude.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _helpers import run_worker
from numpy.testing import assert_allclose

from neofoam.solver.incompressibleVoF.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSchemes,
    PimpleFvSolution,
)
from neofoam.tooling.casebuild import patch

from ...conftest import CLOSED_BOX, OPEN_DOMAIN, VOF_FOUR_CELL_CHANNEL

_WORKER = Path(__file__).parent / "_pressure_reference_worker.py"

_RHO = [1.0, 250.75, 750.25, 1000.0]
_GH = [-4.905, -4.905, -4.905, -4.905]
_P_RGH_FILE = [100.0, 200.0, 300.0, 400.0]
_P_RECONSTRUCTED = [95.095, -1029.92875, -3379.97625, -4505.0]
_P_LEVELLED = [3525.07125, 2400.0475, 50.0, -1075.02375]
_P_RGH_RELEVELLED = [3529.97625, 3629.97625, 3729.97625, 3829.97625]

_RTOL = 1e-13

#: The closed case's cell and value both differ from the default 0, so each is seen to be
#: read. The open case drops both keys: it must run without them.
_VARIANTS = {
    "closed": CLOSED_BOX
    | patch("system/fvSolution", {"PIMPLE.pRefCell": 2, "PIMPLE.pRefValue": 50}),
    "open": OPEN_DOMAIN
    | patch("system/fvSolution", remove=["PIMPLE.pRefCell", "PIMPLE.pRefValue"]),
}


@pytest.fixture(scope="module")
def dumps(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The worker's dump of each variant, by name."""
    root = tmp_path_factory.mktemp("pressure_reference")
    return {
        name: run_worker(_WORKER, (VOF_FOUR_CELL_CHANNEL | variant).build_at(root / name).path)
        for name, variant in _VARIANTS.items()
    }


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("closed", {"cell": 2, "value": 50.0, "needs_ref": True}),
        # setRefCell's no-reference path leaves the cell at -1 and the value at 0.
        ("open", {"cell": -1, "value": 0.0, "needs_ref": False}),
    ],
    ids=["closed", "open"],
)
def test_the_pressure_reference_follows_the_p_rgh_boundary_conditions(
    dumps: dict[str, Any], case: str, expected: dict[str, Any]
) -> None:
    assert dumps[case]["pressure_reference"] == expected


def test_get_ref_cell_value_reads_the_cell_and_is_zero_when_none_is_owned(
    dumps: dict[str, Any],
) -> None:
    """``0/p_rgh`` is the non-uniform list (100 200 300 400). Sampled on the open
    case because the closed one's start-up levelling moves p_rgh off the file
    values before anything can read them. Where no rank owns the cell,
    OpenFOAM's ``returnReduce(refCelli >= 0 ? field[refCelli] : 0, sumOp)`` is 0.
    """
    assert_allclose(
        dumps["open"]["ref_cell_values_of_p_rgh"], _P_RGH_FILE, rtol=_RTOL, atol=0, err_msg="open"
    )
    assert dumps["closed"]["ref_cell_value_without_reference_cell"] == 0.0


@pytest.mark.parametrize(
    ("case", "key", "expected"),
    [
        # The inputs every other expectation is derived from.
        ("closed", "rho", _RHO),
        ("closed", "gh", _GH),
        # Init levels both fields on the closed domain only.
        ("closed", "p_before", _P_LEVELLED),
        ("closed", "p_rgh_before", _P_RGH_RELEVELLED),
        ("open", "p_rgh_before", _P_RGH_FILE),
        # The corrector tail keeps the closed level and only reconstructs p on the open one.
        ("closed", "p_after", _P_LEVELLED),
        ("closed", "p_rgh_after", _P_RGH_RELEVELLED),
        ("closed", "ref_cell_value_of_p_after", 50.0),
        ("open", "p_after", _P_RECONSTRUCTED),
        ("open", "p_rgh_after", _P_RGH_FILE),
    ],
)
def test_the_fields_reach_the_hand_derived_values(
    dumps: dict[str, Any], case: str, key: str, expected: float | list[float]
) -> None:
    assert_allclose(dumps[case][key], expected, rtol=_RTOL, atol=0, err_msg=f"{case}: {key}")


def test_the_corrector_tail_leaves_p_of_an_open_domain_as_init_built_it(
    dumps: dict[str, Any],
) -> None:
    assert_allclose(
        dumps["open"]["p_after"], dumps["open"]["p_before"], rtol=_RTOL, atol=0, err_msg="open: p"
    )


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
