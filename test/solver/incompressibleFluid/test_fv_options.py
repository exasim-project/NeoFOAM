# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``fvOptions`` momentum sources: detection, the source term, and the corrections.

``simpleFoam``/``pimpleFoam``'s ``UEqn.H`` assembles ``… == fvOptions(U)`` and calls
``fvOptions.correct(U)`` after the momentum solve; ``pEqn.H`` calls it once more after the
velocity corrector. The solver only has the model when the case has ``constant/fvOptions``
or ``system/fvOptions``. This module pins that

* either of those files activates the model and nothing else does,
* the term the model hands to the momentum equation is the declared source, in its cell
  zone only, and the assembled ``momentum`` contains it,
* ``correct(U)`` acts on ``U`` *after* the momentum solve, and *again* after the pressure
  corrector has overwritten ``U``.

**Cases.** ``cases/four_cell_channel``: four unit cells in a row along x, the first two in
the ``modelZone`` cellZone (see ``four_cell_channel_cases.py``). A test compares the case
with an ``fvOptions`` dictionary to the same case without one. SIMPLE and PIMPLE each have
their own copy of the momentum hook, so the source is tested on both.

* ``source`` writes ``system/fvOptions``: ``(0 5 0)`` per unit volume
  (``volumeMode specific``). ``SemiImplicitSource`` hands it over as ``source -= V*Su`` and
  ``==`` subtracts that matrix, so the momentum source gains exactly ``+V*Su``.
* ``limit`` writes ``constant/fvOptions``: ``limitVelocity`` scales ``U`` down to ``max 1``
  in the zone. It adds nothing to the matrix and acts through ``correct(U)`` alone. Its case
  starts at ``U = (3 0 0)`` and solves the momentum equation, so the clamp acts on a
  velocity the solve produced; a clamp before the solve would be overwritten.

Tolerances are absolute: every comparison is between O(1) numbers, so a few ulp is the
whole error budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from _helpers import call, run
from pybFoam import fvVectorMatrix

from neofoam.fields.bc import FixedValueBC
from neofoam.fv_options import fvOptions
from neofoam.solver.incompressibleFluid.incompressibleFluid import incompressibleFluid
from neofoam.solver.incompressibleFluid.models.pressure_velocity import (
    pimpleAlgorithm,
    simpleAlgorithm,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.extension import (
    momentum_extension,
)
from neofoam.tooling.casebuild import Pipeline, block_mesh, empty, field, patch

from .._fv_options import limit, source
from .four_cell_channel_cases import four_cell_channel

#: The source ``source`` declares, per unit volume.
_SU = np.array([0.0, 5.0, 0.0])

#: The ``max`` of ``limit``.
_U_MAX = 1.0

#: ``system/blockMeshDict``: the ``modelZone`` block spans ``0 <= x <= 2``.
_ZONE_X_MAX = 2.0

#: A few ulp on an O(1) source; see the module docstring.
_ATOL = 1e-14

#: A flow well above ``max 1`` whose momentum equation is solved.
_FAST_FLOW = (
    four_cell_channel()
    | field("U", internal=(3.0, 0.0, 0.0), bc={"inlet": FixedValueBC(value=(3.0, 0.0, 0.0))})
    | patch("system/fvSolution", {"SIMPLE.momentumPredictor": True})
)

_ALGORITHMS = pytest.mark.parametrize(
    "channel",
    [four_cell_channel(), four_cell_channel("transient")],
    ids=["steady_simple", "transient_pimple"],
)


@dataclass(frozen=True)
class Terms:
    """The source of the terms the models add to the momentum equation, per cell."""

    source: np.ndarray
    options: int
    cell_centres: np.ndarray
    cell_volumes: np.ndarray


def momentum_terms() -> Terms:
    """The ``ext.terms(U)`` the case's models hand to the momentum equation."""
    ctx = incompressibleFluid.instantiate(argv=["incompressibleFluid"]).initialize()
    terms = fvVectorMatrix(momentum_extension.resolve(ctx).terms(ctx.fields["U"]))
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
    """Call the case's production ``momentum`` and ``continuity`` once."""
    ctx = incompressibleFluid.instantiate(argv=["incompressibleFluid"]).initialize()
    # The case's own choice: the SIMPLE or PIMPLE dict of its fvSolution.
    algorithm = simpleAlgorithm if "simple_control" in ctx.models else pimpleAlgorithm
    U = ctx.fields["U"]

    UEqn = call(algorithm.momentum, ctx)["UEqn"]
    matrix_source = np.asarray(UEqn.source()).copy()
    U_after_momentum = np.asarray(U.internalField()).copy()
    call(algorithm.continuity, ctx, UEqn=UEqn)

    return Iteration(
        source=matrix_source,
        U_after_momentum=U_after_momentum,
        U_after_continuity=np.asarray(U.internalField()).copy(),
        cell_centres=np.asarray(ctx.mesh.C().internalField()).copy(),
        cell_volumes=np.asarray(ctx.mesh.V()).copy(),
    )


# --- detection -------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "active"),
    # The two locations fv::options searches, and the same case with neither file.
    [(source("modelZone"), True), (limit("modelZone"), True), (empty(), False)],
    ids=["system_fvOptions", "constant_fvOptions", "no_fvOptions"],
)
def test_only_an_fvoptions_dictionary_activates_the_model(
    options: Pipeline, active: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir((four_cell_channel() | options).build_at(tmp_path / "case").path)

    assert fvOptions.run_detect() is active


# --- fvOptions(U) ------------------------------------------------------------


def test_the_option_returns_the_declared_source_in_its_zone_only(tmp_path: Path) -> None:
    sourced = four_cell_channel() | source("modelZone") | block_mesh()
    case = sourced.build_at(tmp_path / "case")

    terms = run(case, momentum_terms)

    assert terms.options == 1
    in_zone = terms.cell_centres[:, 0] < _ZONE_X_MAX
    expected = np.where(in_zone[:, None], terms.cell_volumes[:, None] * _SU, 0.0)
    assert terms.source == pytest.approx(expected, rel=0, abs=_ATOL)


@_ALGORITHMS
def test_the_momentum_source_gains_the_declared_source_in_the_zone_only(
    channel: Pipeline, tmp_path: Path
) -> None:
    plain_case = (channel | block_mesh()).build_at(tmp_path / "plain")
    sourced_case = (channel | source("modelZone") | block_mesh()).build_at(tmp_path / "sourced")

    plain = run(plain_case, iterate)
    sourced = run(sourced_case, iterate)

    in_zone = sourced.cell_centres[:, 0] < _ZONE_X_MAX
    expected = np.where(in_zone[:, None], sourced.cell_volumes[:, None] * _SU, 0.0)
    assert sourced.source - plain.source == pytest.approx(expected, rel=0, abs=_ATOL)


# --- fvOptions.correct(U), after the momentum solve and after the corrector --


def test_a_correction_leaves_the_momentum_matrix_alone(tmp_path: Path) -> None:
    plain_case = (_FAST_FLOW | block_mesh()).build_at(tmp_path / "plain")
    limited_case = (_FAST_FLOW | limit("modelZone") | block_mesh()).build_at(tmp_path / "limited")

    plain = run(plain_case, iterate)
    limited = run(limited_case, iterate)

    # So the velocity differences below come from correct(U) and nothing else.
    assert limited.source == pytest.approx(plain.source, rel=0, abs=_ATOL)


def test_the_momentum_solve_is_followed_by_the_clamp_inside_the_zone_only(tmp_path: Path) -> None:
    plain_case = (_FAST_FLOW | block_mesh()).build_at(tmp_path / "plain")
    limited_case = (_FAST_FLOW | limit("modelZone") | block_mesh()).build_at(tmp_path / "limited")

    plain = run(plain_case, iterate).U_after_momentum
    limited = run(limited_case, iterate)

    # Both solved the same matrix from the same guess: ``plain`` is what the clamp saw.
    in_zone = limited.cell_centres[:, 0] < _ZONE_X_MAX
    speed = np.linalg.norm(plain, axis=1, keepdims=True)
    assert np.all(speed[in_zone] > _U_MAX)
    expected = np.where(in_zone[:, None], plain * _U_MAX / speed, plain)
    assert limited.U_after_momentum == pytest.approx(expected, rel=0, abs=_ATOL)


def test_the_pressure_corrector_is_followed_by_the_clamp_inside_the_zone(tmp_path: Path) -> None:
    plain_case = (_FAST_FLOW | block_mesh()).build_at(tmp_path / "plain")
    limited_case = (_FAST_FLOW | limit("modelZone") | block_mesh()).build_at(tmp_path / "limited")

    plain = run(plain_case, iterate)
    limited = run(limited_case, iterate)

    # The corrector overwrites U with ``HbyA - rAtU*grad(p)``, which knows no limit: without
    # a second correct(U) the zone leaves continuity above it, as the plain case does.
    in_zone = limited.cell_centres[:, 0] < _ZONE_X_MAX
    assert np.all(np.linalg.norm(plain.U_after_continuity[in_zone], axis=1) > _U_MAX)
    speed = np.linalg.norm(limited.U_after_continuity[in_zone], axis=1)
    assert speed == pytest.approx(_U_MAX, rel=0, abs=_ATOL)
