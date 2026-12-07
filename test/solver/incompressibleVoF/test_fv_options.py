# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``fvOptions`` momentum sources in the VoF momentum and pressure equations.

``interFoam``'s ``UEqn.H`` assembles ``… == fvOptions(rho, U)`` — the
*mass-weighted* source overload, which is where the VoF hook differs from the
single-phase one (``test/solver/incompressibleFluid/test_fv_options.py``, which
also pins detection). The weighting is not a magnitude question here but a
dimensional one: the momentum equation carries ``rho*U/dt*V``, so handing it the
single-phase ``fvOptions(U)`` matrix (``U/dt*V``) aborts in ``fvMatrix``'s own
dimension check rather than quietly producing a wrong number — which is what
makes the source magnitude below sufficient evidence that the right overload is
wired. ``pEqn.H`` then calls ``fvOptions.correct(U)`` a second time, after the
velocity reconstruction, and that call is this module's other subject.

**Cases.** Both start from the package conftest's ``VOF_FOUR_CELL_CHANNEL_DUCT`` template —
the 4-cell unit cube re-cut as an open duct, split into two blocks so the
``source`` cellZone holds only the two cells at ``x < 0.5``, with an inlet at
``x = 0`` and a fixed-pressure outlet at ``x = 1`` so the pressure corrector has
an outflow to balance (and no pressure reference). ``0/alpha.water`` steps
``0, 0.25, 0.75, 1`` across them.

* the ``source`` variant writes a ``system/fvOptions`` with a
  ``vectorSemiImplicitSource``. With ``volumeMode specific`` the declared value
  is the source per unit volume and ``SemiImplicitSource`` hands it to the
  equation as ``eqn += Su``, i.e. ``source -= V*Su``; the momentum equation then
  *subtracts* that matrix (``==`` is ``-``), so the assembled source must shift
  by exactly ``+V*Su`` on the zone and by nothing outside it.
* the ``limited`` variant writes a ``constant/fvOptions`` (the other of the two
  locations ``fv::options`` searches) with a ``limitVelocity`` correction, which
  contributes nothing to the matrix and acts only through ``correct(U)``,
  scaling ``U`` down to ``max`` in magnitude on the zone. It is built with
  ``momentumPredictor yes``, so both correction points are exercised: the one
  after the momentum solve and the one after the pressure corrector overwrites
  ``U``.

Each case is run twice, in two subprocesses (one ``Foam::Time`` per process), so
both variants start from the pristine ``0/`` state and the difference between the
two velocities is attributable to the fvOptions hooks alone.

Tolerances are ``atol`` only: the quantities are O(1) and ``limitVelocity``
rescales by ``sqrt(max²/|U|²)``, so a couple of ulp is the whole error budget,
while the failure this guards against is the term missing entirely. The momentum
source (O(1e3), ``rho*U``) and what an option must leave unchanged are compared to
``_ROUND_OFF`` of the field's peak: at that size ``_ATOL`` is below one ulp.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import run_worker

from neofoam.tooling.casebuild import Pipeline, block_mesh, empty, patch, write

from .conftest import VOF_FOUR_CELL_CHANNEL_DUCT

_HERE = Path(__file__).parent
_WORKER = _HERE / "_fv_options_worker.py"

#: ``system/fvOptions``: ``sources { U ((0 5 0) 0); }``, ``volumeMode specific``.
_SU = np.array([0.0, 5.0, 0.0])

#: ``constant/fvOptions`` of the ``limited`` variant: ``max 1``.
_U_MAX = 1.0

#: ``system/blockMeshDict``: the ``source`` block spans ``0 <= x <= 0.5``.
_SOURCE_X_MAX = 0.5

#: A few ulp on an O(1) quantity; see the module docstring.
_ATOL = 1e-14

#: Round-off relative to the field's peak.
_ROUND_OFF = 1e-12


#: A constant explicit momentum source on the ``source`` cellZone. ``volumeMode
#: specific`` means the value is the source per unit volume, so SemiImplicitSource
#: adds it to the equation as ``eqn += Su``, i.e. shifts the matrix source by
#: ``+V*Su`` on those cells and by nothing elsewhere.
_SOURCE = write(
    "system/fvOptions",
    {
        "momentumSource": {
            "type": "vectorSemiImplicitSource",
            "selectionMode": "cellZone",
            "cellZone": "source",
            "volumeMode": "specific",
            "sources": {"U": "((0 5 0) 0)"},
        }
    },
)

#: ``limitVelocity`` is a *correction*: it contributes nothing to the momentum
#: matrix and acts only through ``fvOptions.correct(U)``, by scaling U down to
#: ``max`` on the ``source`` cellZone. It lives in ``constant/`` on purpose:
#: fv::options searches ``constant/`` first and ``system/`` second, and the solver
#: must find it in either place.
_LIMITED = (
    empty()
    | write(
        "constant/fvOptions",
        {
            "velocityLimit": {
                "type": "limitVelocity",
                "selectionMode": "cellZone",
                "cellZone": "source",
                "max": 1,
            }
        },
    )
    # The clamp is applied by fvOptions.correct(U), which native calls right
    # after the momentum solve -- so this case has to run that solve.
    | patch("system/fvSolution", **{"PIMPLE.momentumPredictor": True})
)

_VARIANTS: dict[str, Pipeline] = {
    "source": empty() | _SOURCE,
    "limited": _LIMITED,
}


def _run_case(name: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    """Compose and mesh the duct case, then run one momentum+continuity pass per variant."""
    pipeline = VOF_FOUR_CELL_CHANNEL_DUCT | _VARIANTS[name] | block_mesh()
    case = pipeline.build_at(tmp_path_factory.mktemp(name) / "case").path
    return {
        variant: run_worker(_WORKER, case, str(case), variant) for variant in ("with", "without")
    }


@pytest.fixture(scope="module")
def vof_four_cell_channel_source(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    """Run the semi-implicit-source case both ways."""
    return _run_case("source", tmp_path_factory)


@pytest.fixture(scope="module")
def vof_four_cell_channel_limited(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    """Run the ``limitVelocity`` case, whose only effect is ``correct(U)``."""
    return _run_case("limited", tmp_path_factory)


def _in_zone(run: dict) -> np.ndarray:
    return np.asarray(run["cell_centres"])[:, 0] < _SOURCE_X_MAX


# --- fvOptions(rho, U) in the momentum equation ----------------------------


def test_the_momentum_source_carries_the_declared_source_inside_the_zone_only(
    vof_four_cell_channel_source: dict[str, dict],
) -> None:
    assert vof_four_cell_channel_source["with"]["options"] == 1
    in_zone = _in_zone(vof_four_cell_channel_source["with"])
    volumes = np.asarray(vof_four_cell_channel_source["with"]["cell_volumes"])[in_zone, None]

    with_source = np.asarray(vof_four_cell_channel_source["with"]["source"])
    without_source = np.asarray(vof_four_cell_channel_source["without"]["source"])
    np.testing.assert_allclose(
        (with_source - without_source)[in_zone],
        volumes * _SU,
        rtol=0,
        atol=_ROUND_OFF * np.abs(without_source).max(),
        err_msg="source: the momentum source does not carry +V*Su",
    )

    # Unchanged outside its cell zone: there the source writes nothing, which is
    # the same guarantee that keeps a case with no fvOptions dictionary assembling
    # the matrix it always did.
    np.testing.assert_allclose(
        with_source[~in_zone],
        without_source[~in_zone],
        rtol=0,
        atol=_ROUND_OFF * np.abs(without_source).max(),
        err_msg="source: the momentum source changed outside the source zone",
    )


# --- fvOptions.correct(U), after the predictor and after the corrector ------


def test_a_correction_leaves_the_momentum_matrix_alone(
    vof_four_cell_channel_limited: dict[str, dict],
) -> None:
    # limitVelocity implements neither addSup nor constrain, so the two
    # assemblies must be the same matrix — which is what makes the velocity
    # differences below attributable to correct(U) and to nothing else.
    without_source = np.asarray(vof_four_cell_channel_limited["without"]["source"])
    np.testing.assert_allclose(
        np.asarray(vof_four_cell_channel_limited["with"]["source"]),
        without_source,
        rtol=0,
        atol=_ROUND_OFF * np.abs(without_source).max(),
        err_msg="limited: a correction changed the momentum matrix",
    )


def test_the_momentum_solve_is_followed_by_the_clamp_inside_the_zone_only(
    vof_four_cell_channel_limited: dict[str, dict],
) -> None:
    in_zone = _in_zone(vof_four_cell_channel_limited["with"])
    unlimited = np.asarray(vof_four_cell_channel_limited["without"]["U_after_momentum"])
    limited = np.asarray(vof_four_cell_channel_limited["with"]["U_after_momentum"])

    # Both runs solved the same matrix from the same initial guess, so
    # ``unlimited`` is exactly the velocity the clamp saw.
    assert np.all(np.linalg.norm(unlimited[in_zone], axis=1) > _U_MAX)
    np.testing.assert_allclose(
        limited[in_zone],
        unlimited[in_zone] * _U_MAX / np.linalg.norm(unlimited[in_zone], axis=1)[:, None],
        rtol=0,
        atol=_ATOL,
        err_msg="limited: the solved velocity was not clamped to max",
    )

    np.testing.assert_allclose(
        limited[~in_zone],
        unlimited[~in_zone],
        rtol=0,
        atol=_ROUND_OFF * np.abs(unlimited).max(),
        err_msg="limited: correct(U) reached outside the source zone",
    )


def test_the_pressure_corrector_is_followed_by_the_clamp_inside_the_zone(
    vof_four_cell_channel_limited: dict[str, dict],
) -> None:
    # pEqn.H's own fvOptions.correct(U): the corrector overwrites U with
    # ``HbyA + rAU*reconstruct(...)``, which knows nothing about the limit, so
    # without the second call the zone would come out of continuity unclamped —
    # as the variant without fvOptions does.
    in_zone = _in_zone(vof_four_cell_channel_limited["with"])
    uncorrected = np.linalg.norm(
        np.asarray(vof_four_cell_channel_limited["without"]["U_after_continuity"])[in_zone], axis=1
    )
    corrected = np.linalg.norm(
        np.asarray(vof_four_cell_channel_limited["with"]["U_after_continuity"])[in_zone], axis=1
    )

    assert np.all(uncorrected > _U_MAX)
    np.testing.assert_allclose(
        corrected,
        _U_MAX,
        rtol=0,
        atol=_ATOL,
        err_msg="limited: the corrected velocity was not clamped to max",
    )
