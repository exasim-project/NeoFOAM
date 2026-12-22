# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``fvOptions`` momentum sources in the VoF momentum and pressure equations.

``interFoam``'s ``UEqn.H`` assembles ``… == fvOptions(rho, U)`` — the *mass-weighted*
overload, which is where the VoF hook differs from the single-phase one
(``test/solver/incompressibleFluid/test_fv_options.py``, which also pins detection). The
momentum equation carries ``rho*U/dt*V``, so the single-phase ``fvOptions(U)`` matrix
(``U/dt*V``) aborts in ``fvMatrix``'s dimension check: the right magnitude below is
sufficient evidence that the right overload is wired. ``pEqn.H`` calls
``fvOptions.correct(U)`` a second time, after the velocity reconstruction.

**Cases.** The conftest's ``VOF_FOUR_CELL_CHANNEL_DUCT``: four cells of volume 0.25 across
an open duct, ``0/alpha.water`` stepping ``0, 0.25, 0.75, 1``, the two cells at ``x < 0.5``
in the ``source`` cellZone. A test compares the case with an ``fvOptions`` dictionary to
the same case without one.

* ``source`` writes ``system/fvOptions``: ``(0 5 0)`` per unit volume
  (``volumeMode specific``). ``SemiImplicitSource`` hands it over as ``source -= V*Su`` and
  ``==`` subtracts that matrix, so the momentum source gains exactly ``+V*Su``.
* ``limit`` writes ``constant/fvOptions``: ``limitVelocity`` scales ``U`` down to ``max 1``
  in the zone. It adds nothing to the matrix and acts through ``correct(U)`` alone. Its case
  has ``momentumPredictor yes``, so the clamp after the momentum solve is called too.

Tolerances are absolute: ``_ATOL`` is a few ulp on the O(1) terms and clamped velocities.
The momentum source is O(1e3) (``rho*U``), where ``_ATOL`` is below one ulp, so it is
compared to ``_ROUND_OFF`` of its peak, as is the velocity outside the zone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _helpers import call, run
from pybFoam import fvVectorMatrix

from neofoam.solver.incompressibleVoF.create_fields import create_init
from neofoam.solver.incompressibleVoF.models.pressure_velocity.extension import momentum_extension
from neofoam.solver.incompressibleVoF.models.pressure_velocity.pimpleAlgorithm import (
    continuity,
    momentum,
)
from neofoam.tooling.casebuild import block_mesh, patch

from .._fv_options import limit, source
from .conftest import VOF_FOUR_CELL_CHANNEL_DUCT

#: The source ``source`` declares, per unit volume.
_SU = np.array([0.0, 5.0, 0.0])

#: The ``max`` of ``limit``.
_U_MAX = 1.0

#: ``system/blockMeshDict``: the ``source`` block spans ``0 <= x <= 0.5``.
_ZONE_X_MAX = 0.5

#: A few ulp on an O(1) quantity; see the module docstring.
_ATOL = 1e-14

#: Round-off relative to the field's peak.
_ROUND_OFF = 1e-12

#: The duct with its momentum equation solved: ``correct(U)`` is called after that solve.
_SOLVED_DUCT = VOF_FOUR_CELL_CHANNEL_DUCT | patch(
    "system/fvSolution", {"PIMPLE.momentumPredictor": True}
)


@dataclass(frozen=True)
class Terms:
    """The source of the terms the models add to the momentum equation, per cell."""

    source: np.ndarray
    options: int
    cell_centres: np.ndarray
    cell_volumes: np.ndarray


def momentum_terms() -> Terms:
    """The ``ext.terms(rho, U)`` the case's models hand to the momentum equation."""
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    ctx = runner.run()
    terms = fvVectorMatrix(
        momentum_extension.resolve(ctx).terms(ctx.fields["rho"], ctx.fields["U"])
    )
    return Terms(
        source=np.asarray(terms.source()).copy(),
        options=len(ctx.models["fv_options"]),
        cell_centres=np.asarray(ctx.mesh.C().internalField()).copy(),
        cell_volumes=np.asarray(ctx.mesh.V()).copy(),
    )


@dataclass(frozen=True)
class Iteration:
    """The momentum matrix's source, and ``U`` after ``momentum`` and after ``continuity``."""

    source: np.ndarray
    U_after_momentum: np.ndarray
    U_after_continuity: np.ndarray
    cell_centres: np.ndarray
    cell_volumes: np.ndarray


def iterate() -> Iteration:
    """Call the production ``momentum`` and ``continuity`` once."""
    runner = create_init(case_dir=Path.cwd())
    runner.argv = ["incompressibleVoF"]
    ctx = runner.run()
    U = ctx.fields["U"]

    UEqn = call(momentum, ctx)["UEqn"]
    matrix_source = np.asarray(UEqn.source()).copy()
    U_after_momentum = np.asarray(U.internalField()).copy()
    call(continuity, ctx, UEqn=UEqn)

    return Iteration(
        source=matrix_source,
        U_after_momentum=U_after_momentum,
        U_after_continuity=np.asarray(U.internalField()).copy(),
        cell_centres=np.asarray(ctx.mesh.C().internalField()).copy(),
        cell_volumes=np.asarray(ctx.mesh.V()).copy(),
    )


# --- fvOptions(rho, U) -------------------------------------------------------


def test_the_option_returns_the_declared_source_in_its_zone_only(tmp_path: Path) -> None:
    sourced = VOF_FOUR_CELL_CHANNEL_DUCT | source("source") | block_mesh()
    case = sourced.build_at(tmp_path / "case")

    terms = run(case, momentum_terms)

    assert terms.options == 1
    in_zone = terms.cell_centres[:, 0] < _ZONE_X_MAX
    expected = np.where(in_zone[:, None], terms.cell_volumes[:, None] * _SU, 0.0)
    assert terms.source == pytest.approx(expected, rel=0, abs=_ATOL)


def test_the_momentum_source_carries_the_declared_source_inside_the_zone_only(
    tmp_path: Path,
) -> None:
    duct = VOF_FOUR_CELL_CHANNEL_DUCT
    plain_case = (duct | block_mesh()).build_at(tmp_path / "plain")
    sourced_case = (duct | source("source") | block_mesh()).build_at(tmp_path / "sourced")

    plain = run(plain_case, iterate)
    sourced = run(sourced_case, iterate)

    in_zone = sourced.cell_centres[:, 0] < _ZONE_X_MAX
    expected = np.where(in_zone[:, None], sourced.cell_volumes[:, None] * _SU, 0.0)
    round_off = _ROUND_OFF * np.abs(plain.source).max()
    assert sourced.source - plain.source == pytest.approx(expected, rel=0, abs=round_off)


# --- fvOptions.correct(U), after the predictor and after the corrector ------


def test_a_correction_leaves_the_momentum_matrix_alone(tmp_path: Path) -> None:
    plain_case = (_SOLVED_DUCT | block_mesh()).build_at(tmp_path / "plain")
    limited_case = (_SOLVED_DUCT | limit("source") | block_mesh()).build_at(tmp_path / "limited")

    plain = run(plain_case, iterate)
    limited = run(limited_case, iterate)

    # So the velocity differences below come from correct(U) and nothing else.
    round_off = _ROUND_OFF * np.abs(plain.source).max()
    assert limited.source == pytest.approx(plain.source, rel=0, abs=round_off)


def test_the_momentum_solve_is_followed_by_the_clamp_inside_the_zone_only(tmp_path: Path) -> None:
    plain_case = (_SOLVED_DUCT | block_mesh()).build_at(tmp_path / "plain")
    limited_case = (_SOLVED_DUCT | limit("source") | block_mesh()).build_at(tmp_path / "limited")

    plain = run(plain_case, iterate).U_after_momentum
    limited = run(limited_case, iterate)

    # Both solved the same matrix from the same guess: ``plain`` is what the clamp saw.
    in_zone = limited.cell_centres[:, 0] < _ZONE_X_MAX
    speed = np.linalg.norm(plain[in_zone], axis=1, keepdims=True)
    assert np.all(speed > _U_MAX)
    clamped = plain[in_zone] * _U_MAX / speed
    assert limited.U_after_momentum[in_zone] == pytest.approx(clamped, rel=0, abs=_ATOL)
    round_off = _ROUND_OFF * np.abs(plain).max()
    assert limited.U_after_momentum[~in_zone] == pytest.approx(
        plain[~in_zone], rel=0, abs=round_off
    )


def test_the_pressure_corrector_is_followed_by_the_clamp_inside_the_zone(tmp_path: Path) -> None:
    plain_case = (_SOLVED_DUCT | block_mesh()).build_at(tmp_path / "plain")
    limited_case = (_SOLVED_DUCT | limit("source") | block_mesh()).build_at(tmp_path / "limited")

    plain = run(plain_case, iterate)
    limited = run(limited_case, iterate)

    # The corrector overwrites U with ``HbyA + rAU*reconstruct(...)``, which knows no limit:
    # without a second correct(U) the zone leaves continuity above it, as the plain case does.
    in_zone = limited.cell_centres[:, 0] < _ZONE_X_MAX
    assert np.all(np.linalg.norm(plain.U_after_continuity[in_zone], axis=1) > _U_MAX)
    speed = np.linalg.norm(limited.U_after_continuity[in_zone], axis=1)
    assert speed == pytest.approx(_U_MAX, rel=0, abs=_ATOL)
