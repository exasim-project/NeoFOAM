# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoN field reader translates the four *local* OpenFOAM patch types.

``NeoFOAM::readVolBoundaryConditions`` translates every OpenFOAM ``fvPatchField``
type into a NeoN boundary dictionary through a whitelist keyed on the type word;
a type outside it kills the run during initialisation ("Unsupported boundary
condition type"). ``slip``, ``surfaceNormalFixedValue``, ``uniformTotalPressure``
and ``movingWallVelocity`` were missing, which is what stopped 8 of the
incompressibleFluid tutorials on the NeoN backend before a single time step.

The case (``localPatchTypes``, built by :func:`_box` from the turbulence tests'
:data:`~turbulence._parity_case.TURBULENCE_BOX`) is a unit cube of 2 x 2 x 2 cells
whose six axis-aligned patches carry one of those types each, written exactly as the
tutorials write them (``simpleCar``'s ramped intake, ``TJunction``'s ``p0`` time
table, ``oscillatingInletACMI2D``'s wall ``value``). Axis-aligned patches make the
face normals the axis unit vectors, so the expected values below are exact, not
mesh-dependent.

Two of the four are approximations and their expectation is written against the
approximation, not against OpenFOAM: ``movingWallVelocity`` becomes a stationary
no-slip wall — which is why the case gives it a non-zero ``value`` that the
translation must discard — and ``surfaceNormalFixedValue`` ignores the ``ramp``
Function1, which OpenFOAM evaluates to 0 at t=0. Each must announce itself, so the
notices are asserted too.

A sibling case (``freestreamPatchTypes``) covers the far-field family that
stopped ``simpleFoam/airFoil2D``: ``freestreamVelocity``, ``freestreamPressure`` and
scalar ``freestream``. Every one of them carries a ``freestreamValue`` away from its
internal field, so an expectation of the internal value can only come from the
Neumann behaviour the translation produces. All three are approximations and
announce themselves: ``freestream`` is OpenFOAM's ``inletOutlet`` under another key
name, but NeoN's ``inletOutlet`` degenerates to zeroGradient without a flux context,
so the value is pinned instead of lost.

The read runs in a subprocess because an unsupported type aborts the process.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import neon._neon as nn
import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run
from turbulence._parity_case import (
    TURBULENCE_BOX,
    TURBULENCE_SCHEMES,
    TURBULENCE_SOLVERS,
    box_mesh,
)

from neofoam import neofoam_bindings as nfb
from neofoam.tooling.casebuild import CaseDir, Pipeline, Step, block_mesh, patch, write

#: The patches of the base's unit cube; the three of :data:`WALLS` are ``wall`` patches.
PATCHES = ("xMin", "xMax", "yMin", "yMax", "zMin", "zMax")
WALLS = ("yMax", "zMin", "zMax")

#: Nothing is solved here (the fields are only read), but the runtime reads
#: ``fvSolution``, so it carries one plain entry per field.
_FIELD_SOLVERS = {
    "solvers.p": {"solver": "PCG", "preconditioner": "diagonal", "tolerance": 1e-06, "relTol": 0},
    "solvers.U": {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-06, "relTol": 0},
    "PIMPLE.nCorrectors": 1,
}


def _pressure(patches: dict[str, dict[str, object]]) -> Step:
    """Write ``0/p`` on an internal field of 5: *patches* as given, the rest zeroGradient."""
    header = {"version": 2.0, "format": "ascii", "class": "volScalarField", "object": "p"}
    boundary = {name: patches.get(name, {"type": "zeroGradient"}) for name in PATCHES}
    return write(
        "0/p",
        {
            "FoamFile": header,
            "dimensions": "[0 2 -2 0 0 0 0]",
            "internalField": "uniform 5",
            "boundaryField": boundary,
        },
    )


def _box(velocity: dict[str, object], pressure: dict[str, dict[str, object]]) -> Pipeline:
    """The 2 x 2 x 2 unit cube, ``0/U`` (1 2 3) with the *velocity* patches, and ``0/p``.

    Every patch is axis-aligned, so its face normals are exactly the axis unit vectors
    the expectations below are written against. The base's turbulence schemes and
    solvers go: nothing here reads them.
    """
    return (
        TURBULENCE_BOX
        | box_mesh((2, 2, 2), WALLS)
        | patch("0/U", velocity, internalField="uniform (1 2 3)")
        | _pressure(pressure)
        | patch("system/fvSchemes", remove=TURBULENCE_SCHEMES)
        | patch(
            "system/fvSolution",
            _FIELD_SOLVERS,
            remove=[*TURBULENCE_SOLVERS, "PIMPLE.momentumPredictor"],
        )
        | block_mesh()
    )


#: The four local types on ``0/U``; ``xMax`` keeps the base's zeroGradient.
#:
#: * ``xMin``: refValue and ramp as the simpleFoam/simpleCar intake writes them.
#: * ``yMax``: a non-zero ``value`` the static-mesh translation must discard.
LOCAL_VELOCITY: dict[str, object] = {
    "boundaryField.xMin": {
        "type": "surfaceNormalFixedValue",
        "refValue": "uniform 1.2",
        "ramp": "table ((0 0) (10 1))",
    },
    "boundaryField.yMin": {"type": "slip"},
    "boundaryField.yMax": {"type": "movingWallVelocity", "value": "uniform (3 0 0)"},
    "boundaryField.zMin": {"type": "noSlip"},
    "boundaryField.zMax": {"type": "noSlip"},
}

#: ``p0`` as a time table, as pimpleFoam/RAS/TJunction writes it: the start-time entry
#: (10) is what the patch must hold, not the later one (40) and not the internal field
#: an extrapolating fallback would give.
LOCAL_PRESSURE: dict[str, dict[str, object]] = {
    "xMax": {"type": "uniformTotalPressure", "p0": "table ((0 10) (1 40))"},
}

#: The far field as simpleFoam/airFoil2D writes it, except that the freestreamValue
#: differs from the internal field: the expectation then tells the fixedValue
#: translation apart from a zeroGradient fallback.
FREESTREAM_VELOCITY: dict[str, object] = {
    "boundaryField.xMin": {
        "type": "freestreamVelocity",
        "freestreamValue": "uniform (25.75 3.62 0)",
    },
    **{f"boundaryField.{name}": {"type": "noSlip"} for name in ("yMin", "yMax", "zMin", "zMax")},
}

#: Both freestream forms carry a freestreamValue away from the internal field, so an
#: expectation of the internal value can only come from the Neumann behaviour each one
#: translates to.
FREESTREAM_PRESSURE: dict[str, dict[str, object]] = {
    "xMax": {"type": "freestreamPressure", "freestreamValue": "uniform 11"},
    "yMin": {"type": "freestream", "freestreamValue": "uniform 13"},
}

#: The two cases, by the name their messages carry.
PIPELINES = {
    "localPatchTypes": _box(LOCAL_VELOCITY, LOCAL_PRESSURE),
    "freestreamPatchTypes": _box(FREESTREAM_VELOCITY, FREESTREAM_PRESSURE),
}

#: ``0/U`` internal field — every expectation below is derived from it.
INTERNAL_U = (1.0, 2.0, 3.0)

#: Per-patch boundary velocity the NeoN reader must produce for ``0/U``.
#:
#: * ``xMin``: surfaceNormalFixedValue, refValue 1.2 on the outward normal (-1 0 0).
#: * ``xMax``: zeroGradient — the internal value, the control.
#: * ``yMin``: slip on the outward normal (0 -1 0) — the normal component removed.
#: * ``yMax``: movingWallVelocity — the static-mesh approximation, *not* its ``value``.
#: * ``zMin`` / ``zMax``: noSlip.
EXPECTED_U = {
    "xMin": (-1.2, 0.0, 0.0),
    "xMax": INTERNAL_U,
    "yMin": (1.0, 0.0, 3.0),
    "yMax": (0.0, 0.0, 0.0),
    "zMin": (0.0, 0.0, 0.0),
    "zMax": (0.0, 0.0, 0.0),
}

#: Per-patch boundary pressure for ``0/p``: ``xMax`` is pinned at p0(t=0) = 10,
#: every other patch is zeroGradient on an internal field of 5.
EXPECTED_P = {
    "xMin": 5.0,
    "xMax": 10.0,
    "yMin": 5.0,
    "yMax": 5.0,
    "zMin": 5.0,
    "zMax": 5.0,
}

#: The far-field velocities of ``freestreamPatchTypes``, whose internal field is
#: also :data:`INTERNAL_U`.
#:
#: * ``xMin``: freestreamVelocity — exactly its ``freestreamValue``, which the case
#:   deliberately sets away from the internal field.
#: * ``xMax``: zeroGradient — the internal value, the control.
#: * ``yMin`` / ``yMax`` / ``zMin`` / ``zMax``: noSlip.
FREESTREAM_EXPECTED_U = {
    "xMin": (25.75, 3.62, 0.0),
    "xMax": INTERNAL_U,
    "yMin": (0.0, 0.0, 0.0),
    "yMax": (0.0, 0.0, 0.0),
    "zMin": (0.0, 0.0, 0.0),
    "zMax": (0.0, 0.0, 0.0),
}

#: The far-field pressures of ``freestreamPatchTypes`` on an internal field of 5.
#:
#: * ``xMax``: freestreamPressure is translated to zeroGradient, so its
#:   ``freestreamValue`` of 11 must not appear — it holds the internal value.
#: * ``yMin``: scalar freestream is pinned at its ``freestreamValue`` of 13. Mapping it
#:   to NeoN's inletOutlet would read as exact but degenerates to zeroGradient without a
#:   flux context, which on airFoil2D let the far-field nuTilda grow from 4e-05 to ~41
#:   against a native peak of 0.29. The internal value of 5 is what that regression
#:   would show here.
#: * the rest: zeroGradient, holding the internal value.
FREESTREAM_EXPECTED_P = {
    "xMin": 5.0,
    "xMax": 5.0,
    "yMin": 13.0,
    "yMax": 5.0,
    "zMin": 5.0,
    "zMax": 5.0,
}

#: Substrings every approximated translation of a case must print — the patch it hit
#: and what it dropped.
LOCAL_NOTICES = (
    "movingWallVelocity on patch 'yMax'",
    "stationary no-slip wall",
    "surfaceNormalFixedValue on patch 'xMin'",
    "`ramp` Function1",
    "uniformTotalPressure on patch 'xMax'",
)

FREESTREAM_NOTICES = (
    "freestreamVelocity on patch 'xMin'",
    "fixedValue at the freestreamValue",
    "freestreamPressure on patch 'xMax'",
    "approximated as zeroGradient",
    "freestream on patch 'yMin'",
)

#: One entry per case: the case name, its two expectation tables and the notices
#: its approximations owe the user.
CASES = [
    pytest.param("localPatchTypes", EXPECTED_U, EXPECTED_P, LOCAL_NOTICES, id="localPatchTypes"),
    pytest.param(
        "freestreamPatchTypes",
        FREESTREAM_EXPECTED_U,
        FREESTREAM_EXPECTED_P,
        FREESTREAM_NOTICES,
        id="freestreamPatchTypes",
    ),
]

#: Field values are read and copied, never solved for, so they must be exact to
#: round-off — no linear-solver residual enters.
TOLERANCE = 1e-12


def _per_patch(runtime: nfb.RunTime, values: np.ndarray) -> dict[str, np.ndarray]:
    """Split flat boundary values into named patches, in OpenFOAM patch order."""
    # The boundary mesh is indexed, not iterated: pybFoam's fvBoundaryMesh.__iter__
    # aborts the process.
    boundary = runtime.mesh.boundary()
    per_patch = {}
    start = 0
    for patch_id in range(len(boundary)):
        patch = boundary[patch_id]
        end = start + patch.size()
        per_patch[str(patch.name())] = values[start:end].copy()
        start = end
    return per_patch


@dataclass(frozen=True)
class BoundaryValues:
    velocity: dict[str, np.ndarray]
    pressure: dict[str, np.ndarray]


def read_patch_values() -> BoundaryValues:
    nn.initialize(["neon"])

    # Time borrows argList, and the adapter borrows Time.
    arg_list = pyf.argList(["local_patch_types"])
    neon_time = pyf.Time(arg_list)
    runtime = nfb.create_adapter_run_time(neon_time)
    runtime.fv_schemes_dict = nfb.map_fv_schemes(runtime.fv_schemes_dict)

    velocity_field = nfb.read_vector_volume_field(runtime, "U")
    velocity = nfb.vector_boundary_values(velocity_field)
    pressure_field = nfb.read_scalar_volume_field(runtime, "p")
    pressure = pressure_field.boundary_data_value()
    return BoundaryValues(
        _per_patch(runtime, np.asarray(velocity.copy_to_host())),
        _per_patch(runtime, np.asarray(pressure.copy_to_host())),
    )


@pytest.fixture
def staged_case(tmp_path: Path, request: pytest.FixtureRequest) -> CaseDir:
    """The requested case, built in *tmp_path* under its name."""
    name = request.param
    return PIPELINES[name].build_at(tmp_path / name)


@pytest.mark.parametrize(
    "staged_case, expected_u, expected_p, expected_notices", CASES, indirect=["staged_case"]
)
def test_local_patch_types_translate_to_neon_boundary_values(
    staged_case: CaseDir,
    expected_u: dict[str, tuple[float, float, float]],
    expected_p: dict[str, float],
    expected_notices: tuple[str, ...],
) -> None:
    """Every patch type in the case reads and lands on its documented boundary value."""
    values = run(staged_case, read_patch_values)
    velocity = values.velocity
    for name, expected in expected_u.items():
        np.testing.assert_allclose(
            velocity[name],
            np.broadcast_to(expected, velocity[name].shape),
            rtol=TOLERANCE,
            atol=TOLERANCE,
            err_msg=f"{staged_case.path.name}: U on patch {name}",
        )
    pressure = values.pressure
    for name, expected in expected_p.items():
        np.testing.assert_allclose(
            pressure[name],
            expected,
            rtol=TOLERANCE,
            atol=TOLERANCE,
            err_msg=f"{staged_case.path.name}: p on patch {name}",
        )


@pytest.mark.parametrize(
    "staged_case, expected_u, expected_p, expected_notices", CASES, indirect=["staged_case"]
)
def test_approximated_patch_types_announce_the_approximation(
    staged_case: CaseDir,
    expected_u: dict[str, tuple[float, float, float]],
    expected_p: dict[str, float],
    expected_notices: tuple[str, ...],
) -> None:
    """Every degraded translation prints a notice naming its patch and what it dropped."""
    run(staged_case, read_patch_values)
    output = staged_case.log(read_patch_values)
    for notice in expected_notices:
        assert notice in output, f"{staged_case.path.name}: missing notice {notice!r}"


def test_untranslated_patch_type_still_fails_naming_the_type_and_patch(tmp_path: Path) -> None:
    """A type outside the table keeps failing with the supported-type list.

    ``pressureInletVelocity`` is an OpenFOAM patch type the table does not carry (and
    a near-miss for the ``pressureInletOutletVelocity`` it does), so the read gets
    past OpenFOAM's own run-time selection and reaches the translation gate.
    """
    velocity = {**LOCAL_VELOCITY, "boundaryField.yMax.type": "pressureInletVelocity"}
    case = _box(velocity, LOCAL_PRESSURE).build_at(tmp_path / "untranslatedPatchType")

    diagnostic = "Unsupported boundary condition type 'pressureInletVelocity' on patch 'yMax'"
    with pytest.raises(pytest.fail.Exception, match=diagnostic):
        run(case, read_patch_values)

    assert "Supported types:" in case.log(read_patch_values)
